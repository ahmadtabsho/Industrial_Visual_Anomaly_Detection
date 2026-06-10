"""
Reproduction harness — load SAVED models for every method and re-evaluate them
under the corrected metric set. NO training happens here (except PA-CLIP, which is
zero-shot and rebuilds its memory bank at test time by design).

Why a CLI with isolated "groups" instead of one notebook loop:
  MadCLIP and MADPOT each ship their OWN packages named CLIP/ Prompt/ dataset/
  utils/ loss, and each os.chdir()s into its own repo. They collide with each
  other and with the main-4 src/ imports, so they cannot share a Python process.
  The reproduction notebook therefore calls this script once per group, each in a
  fresh subprocess, all merging into the same results JSON.

Metric set (decided 2026-06-08): image_auroc, pixel_auroc, pap, au_pro (fixed,
  skew-invariant quantile sweep), seg_f1, throughput. DSC is dropped (it is
  identical to SegF1 by construction).

Checkpoint coverage:
  KAIST Dual-KD : results/kaist/<DS>/<cat>/ckpt_final.pt   (17/30 saved; rest -> null)
  KAIST+pAP(C1) : results/kaist_c1/<DS>/<cat>/ckpt_final.pt (30/30)
  GCAFlow       : results/gcaflow/<DS>/<cat>/ckpt_final.pt  (30/30)
  UniAS         : results/unias/<DS>/<cat>/ckpt_final.pt    (30/30)
  PA-CLIP       : zero-shot (no checkpoint)
  MadCLIP       : third_party/MadCLIP-main/ckpt/<cat>.pth   (30/30)
  MADPOT        : third_party/MADPOT-main/ckpt/<cat>.pth    (30/30)

Usage:
  python scripts/repro_eval.py --group main4   [--methods ...] [--datasets ...] [--cats ...] [--limit N]
  python scripts/repro_eval.py --group madclip [--datasets ...] [--cats ...] [--limit N]
  python scripts/repro_eval.py --group madpot  [--datasets ...] [--cats ...] [--limit N]

Default output: results/repro_eval.json   (override with --out)
"""
import sys, os, json, argparse, time, gc, traceback

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Canonical dataset display names + ckpt-dir tokens used across the project.
DATASET_TOKEN = {'MVTec AD': 'MVTec_AD', 'VisA': 'VisA', 'BTAD': 'BTAD'}
METRIC_KEYS   = ['image_auroc', 'pixel_auroc', 'pap', 'au_pro', 'seg_f1', 'throughput']


def _metrics(r):
    return {
        'image_auroc': round(r.image_auroc, 2),
        'pixel_auroc': round(r.pixel_auroc, 2),
        'pap':         round(r.pap,         2),
        'au_pro':      round(r.au_pro,      2),
        'seg_f1':      round(r.seg_f1,      2),
        'throughput':  round(r.throughput,  1),
    }


def _merge_save(out_path, method, dataset, category, payload):
    """Read-modify-write the shared JSON so concurrent group subprocesses accrete."""
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    res.setdefault(method, {}).setdefault(dataset, {})[category] = payload
    json.dump(res, open(out_path, 'w'), indent=2)


# ──────────────────────────────────────────────────────────────────────────────
# GROUP: main4  (KAIST Dual-KD, KAIST+pAP C1, GCAFlow, UniAS, PA-CLIP)
# ──────────────────────────────────────────────────────────────────────────────
def run_main4(args):
    sys.path.insert(0, PROJECT_ROOT)
    os.chdir(PROJECT_ROOT)
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    import numpy as np
    from tqdm import tqdm
    import torchvision.transforms as T

    from src.data.mvtec import MVTecDataset, MVTEC_CATEGORIES
    from src.data.visa  import VisADataset,  VISA_CATEGORIES
    from src.data.btad  import BTADDataset,  BTAD_CATEGORIES
    from src.data       import get_dataloader
    from src.metrics.evaluation import evaluate_all

    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    catalog = [
        ('MVTec AD', list(MVTEC_CATEGORIES), 'datasets/mvtec-ad',              MVTecDataset),
        ('VisA',     list(VISA_CATEGORIES),  'datasets/VisA_anomaly_detection', VisADataset),
        ('BTAD',     list(BTAD_CATEGORIES),  'datasets/BTAD',                   BTADDataset),
    ]
    # apply CLI filters
    if args.datasets:
        catalog = [c for c in catalog if c[0] in args.datasets]
    def _cats(cs):
        cs = [c for c in cs if (not args.cats or c in args.cats)]
        return cs[:args.limit] if args.limit else cs

    dinov2_tf = T.Compose([
        T.Resize((448, 448), interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(392), T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def load_trainable(model, path):
        sd = torch.load(path, map_location=DEVICE)
        model.load_state_dict(sd, strict=False)   # ckpt holds trainable params only
        return model

    @torch.no_grad()
    def score_predict(model, loader):
        """Generic scorer for models exposing predict(imgs)->(score, score_map)."""
        model.eval()
        lbls, iscores, mks, smaps = [], [], [], []
        t0, n = time.time(), 0
        for imgs, lbl, msk, _ in tqdm(loader, desc='  eval', leave=False):
            imgs = imgs.to(DEVICE)
            sc, sm = model.predict(imgs)
            lbls.append(lbl.numpy()); iscores.append(sc.cpu().numpy())
            mks.append(msk.squeeze(1).numpy()); smaps.append(sm.squeeze(1).cpu().numpy())
            n += imgs.shape[0]
        tput = n / (time.time() - t0)
        return (np.concatenate(lbls), np.concatenate(iscores),
                np.concatenate(mks), np.concatenate(smaps), tput)

    def free(*objs):
        for o in objs:
            del o
        gc.collect(); torch.cuda.is_available() and torch.cuda.empty_cache()

    # ---- method builders: (method_name, ckpt_root, build_fn, transform, img_size) ----
    def build_kaist():
        from src.models.kaist_dual_kd.model import KAISTDualKD
        return KAISTDualKD(img_size=392, drop_rate=0.2).to(DEVICE)

    def build_gcaflow():
        from src.models.gca_flow.model import GCAFlow
        return GCAFlow(n_blocks_per_scale=[8, 6, 4], expand=4, img_size=256, top_k=25).to(DEVICE)

    def build_unias():
        from src.models.uni_as.model import UniAS
        return UniAS(img_size=224, query_dim=256, n_levels=4, n_heads=8, ffn_dim=1024).to(DEVICE)

    CKPT_METHODS = {
        'KAIST Dual-KD':  dict(root='results/kaist',    build=build_kaist,   tf=dinov2_tf, img=392),
        'KAIST+pAP (C1)': dict(root='results/kaist_c1', build=build_kaist,   tf=dinov2_tf, img=392),
        'GCAFlow':        dict(root='results/gcaflow',  build=build_gcaflow, tf=None,      img=256),
        'UniAS':          dict(root='results/unias',    build=build_unias,   tf=None,      img=224),
    }
    want = args.methods or (list(CKPT_METHODS) + ['PA-CLIP'])

    # ---- checkpoint-based methods ----
    for method in [m for m in CKPT_METHODS if m in want]:
        cfg = CKPT_METHODS[method]
        for ds_name, cats, root, DS in catalog:
            for cat in _cats(cats):
                ck = f"{cfg['root']}/{DATASET_TOKEN[ds_name]}/{cat}/ckpt_final.pt"
                if not os.path.exists(ck):
                    print(f"[{method}] {ds_name}/{cat}: NO CKPT -> null")
                    _merge_save(args.out, method, ds_name, cat, None)
                    continue
                try:
                    print(f"[{method}] {ds_name}/{cat}: loading {ck}")
                    kw = dict(root=root, category=cat, split='test', img_size=cfg['img'])
                    if cfg['tf'] is not None:
                        kw.update(mask_size=cfg['img'], transform=cfg['tf'])
                    te = DS(**kw)
                    ld = get_dataloader(te, batch_size=4, shuffle=False, num_workers=4)
                    model = load_trainable(cfg['build'](), ck)
                    lab, isc, mk, sm, tp = score_predict(model, ld)
                    r = evaluate_all(method, ds_name, cat, lab, isc, mk, sm,
                                     throughput=tp, aupro_thresholds=100)
                    print(f"    AUROC={r.image_auroc:.1f} pAUROC={r.pixel_auroc:.1f} "
                          f"pAP={r.pap:.1f} AU-PRO={r.au_pro:.1f} SegF1={r.seg_f1:.1f}")
                    _merge_save(args.out, method, ds_name, cat, _metrics(r))
                    free(model)
                except Exception:
                    print(f"  ERROR {method} {ds_name}/{cat}:"); traceback.print_exc(); free()

    # ---- PA-CLIP (zero-shot; no checkpoint, memory bank rebuilt per category) ----
    if 'PA-CLIP' in want:
        from src.models.pa_clip.model import PACLIP
        from torch.utils.data import Dataset as TorchDataset
        from PIL import Image as PILImage
        MASK_SIZE = 224
        model = PACLIP(clip_model='ViT-L-14-336', pretrained='openai',
                       scales=(1, 3, 5), normal_ratio=0.10, coreset_frac=0.10,
                       alpha=0.5, temperature=0.07, device=DEVICE)
        pre = model.preprocess

        class CLIPWrapper(TorchDataset):
            def __init__(self, base): self.base = base
            def __len__(self): return len(self.base)
            def __getitem__(self, idx):
                s = self.base.samples[idx]
                img = pre(PILImage.open(s['image_path']).convert('RGB'))
                mp = s.get('mask_path')
                if mp and os.path.exists(str(mp)):
                    arr = np.array(PILImage.open(mp).convert('L').resize(
                        (MASK_SIZE, MASK_SIZE), PILImage.NEAREST), dtype=np.uint8)
                    mask = torch.from_numpy((arr > 0).astype(np.float32)).unsqueeze(0)
                else:
                    mask = torch.zeros(1, MASK_SIZE, MASK_SIZE)
                return (img, torch.tensor(s['label'], dtype=torch.long), mask, {})

        for ds_name, cats, root, DS in catalog:
            for cat in _cats(cats):
                try:
                    print(f"[PA-CLIP] {ds_name}/{cat}: zero-shot")
                    base = DS(root=root, category=cat, split='test', img_size=MASK_SIZE)
                    ld = get_dataloader(CLIPWrapper(base), batch_size=8, shuffle=False, num_workers=4)
                    model.to(DEVICE)
                    if hasattr(model.memory, 'reset'): model.memory.reset()
                    model.build_memory(ld, cat)
                    lbls, iscores, mks, smaps = [], [], [], []
                    t0, n = time.time(), 0
                    model.eval()
                    with torch.no_grad():
                        for imgs, lbl, msk, _ in tqdm(ld, desc='  eval', leave=False):
                            imgs = imgs.to(DEVICE)
                            sc, sm = model.predict(imgs, cat)
                            sm = torch.nn.functional.interpolate(
                                sm, size=(MASK_SIZE, MASK_SIZE), mode='bilinear', align_corners=False)
                            lbls.append(lbl.numpy()); iscores.append(sc.cpu().numpy())
                            mks.append(msk.squeeze(1).numpy()); smaps.append(sm.squeeze(1).cpu().numpy())
                            n += imgs.shape[0]
                    tp = n / (time.time() - t0)
                    r = evaluate_all('PA-CLIP', ds_name, cat,
                                     np.concatenate(lbls), np.concatenate(iscores),
                                     np.concatenate(mks), np.concatenate(smaps),
                                     throughput=tp, aupro_thresholds=100)
                    print(f"    AUROC={r.image_auroc:.1f} pAUROC={r.pixel_auroc:.1f} "
                          f"pAP={r.pap:.1f} AU-PRO={r.au_pro:.1f} SegF1={r.seg_f1:.1f}")
                    _merge_save(args.out, 'PA-CLIP', ds_name, cat, _metrics(r))
                    model.cpu(); torch.cuda.empty_cache()
                except Exception:
                    print(f"  ERROR PA-CLIP {ds_name}/{cat}:"); traceback.print_exc()
                    model.cpu(); torch.cuda.empty_cache(); gc.collect()


# ──────────────────────────────────────────────────────────────────────────────
# GROUP: madclip / madpot  (few-shot CLIP methods living in third_party/)
# ──────────────────────────────────────────────────────────────────────────────
def run_clip_method(args, which):
    """which in {'madclip','madpot'}. Builds the model, loads the saved per-category
    checkpoint (adapters + learned prompts), scores the held-out test set with the
    method's own anomaly-map fusion, and evaluates with the fixed harness."""
    if which == 'madclip':
        REPO = os.path.join(PROJECT_ROOT, 'third_party', 'MadCLIP-main')
        CKPT = os.path.join(REPO, 'ckpt'); METHOD = 'MadCLIP'
    else:
        REPO = os.path.join(PROJECT_ROOT, 'third_party', 'MADPOT-main')
        CKPT = os.path.join(REPO, 'ckpt'); METHOD = 'MADPOT'

    # purge any colliding modules, then make this repo importable
    for m in list(sys.modules):
        if m.split('.')[0] in {'CLIP', 'Prompt', 'dataset', 'utils', 'loss'}:
            del sys.modules[m]
    for p in (REPO, PROJECT_ROOT):
        if p in sys.path: sys.path.remove(p)
    sys.path.insert(0, PROJECT_ROOT)
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

    import argparse as _ap, copy, random
    import numpy as np, torch
    from torch.nn import functional as F
    from CLIP.clip import create_model
    from dataset.industrial_few import (IndustrialDataset, CLASS_INDEX,
                                        MVTEC_CLASSES, BTAD_CLASSES, VISA_CLASSES)
    from src.metrics.evaluation import evaluate_all
    DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    def setup_seed(s):
        torch.manual_seed(s); torch.cuda.manual_seed_all(s)
        np.random.seed(s); random.seed(s)
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

    GROUPS = {'MVTec AD': MVTEC_CLASSES, 'BTAD': BTAD_CLASSES, 'VisA': VISA_CLASSES}
    base = _ap.Namespace(
        data_path=os.path.join(PROJECT_ROOT, 'datasets') + '/', shot=4, iterate=0,
        img_size=240, seed=111, model_name='ViT-L-14-336', pretrain='openai',
        features_list=[6, 12, 18, 24], dec_type='mean', loss_type='sigmoid',
        visionA='MFCFC', adapter_res_mood=0.0, text_mood='learnable_all',
        contrast_mood='yes', batch_size=8, learning_rate=0.001, epoch=50,
        save_path=os.path.join(REPO, 'ckpt') + '/')

    clip_model = create_model(model_name=base.model_name, img_size=base.img_size, device=DEVICE,
                              pretrained=base.pretrain, require_pretrained=True)
    clip_model.to(DEVICE).eval()
    for p in clip_model.parameters(): p.requires_grad = False

    if which == 'madclip':
        from Prompt.promptChooser import PromptChooser
        from CLIP.adapter_shared import CLIP_Inplanted
        from loss import Loss_detection

        @torch.no_grad()
        def score(model, loader, text_chooser, loss_det):
            tf = text_chooser()
            labels, masks, maps = [], [], []
            t0, n = time.perf_counter(), 0
            for image, y, mask in loader:
                image = image.to(DEVICE); n += image.shape[0]
                with torch.cuda.amp.autocast():
                    _, det_model, seg_model = model(image, tf)
                    amaps = []
                    for layer in range(len(seg_model)):
                        s = loss_det.sync_AS(seg_model[layer])
                        amap = 0.5 * (1 - s[:, 0, :, :]) + 0.5 * s[:, 1, :, :]
                        amaps.append(amap.float().cpu().numpy())
                    maps.append(np.sum(np.stack(amaps), axis=0))
                masks.append(mask.squeeze(1).cpu().numpy())
                labels.append(np.asarray(y).reshape(-1))
            dt = time.perf_counter() - t0
            maps = np.concatenate(maps, 0)
            masks = (np.concatenate(masks, 0) > 0.5).astype(np.int_)
            labels = np.concatenate(labels, 0).astype(np.int_)
            maps = (maps - maps.min()) / (1e-4 + maps.max() - maps.min())
            img = maps.reshape(maps.shape[0], -1).max(axis=1)
            return labels, img, masks, maps, (n / dt if dt > 0 else 0.0)

        def build_and_load(a):
            model = CLIP_Inplanted(a, clip_model=clip_model).to(DEVICE); model.eval()
            text_chooser = PromptChooser(clip_model, a, DEVICE)
            loss_det = Loss_detection(args=a, device=DEVICE, loss_type=a.loss_type,
                                      dec_type=a.dec_type, lr=0.001)
            ck = torch.load(os.path.join(CKPT, f'{a.obj}.pth'), map_location=DEVICE)
            model.normal_det_adapters.load_state_dict(ck['normal_det_adapters'])
            model.abnormal_det_adapters.load_state_dict(ck['abnormal_det_adapters'])
            text_chooser.prompt_maker_normal.load_state_dict(ck['prompt_maker_normal'])
            text_chooser.prompt_maker_abnormal.load_state_dict(ck['prompt_maker_abnormal'])
            return model, text_chooser, loss_det

    else:  # madpot
        from CLIP.adapter_OT import CLIP_Inplanted
        from Prompt.Prompt_chooser import PromptChooser
        # MADPOT-specific config (must match how the saved ckpt was trained)
        base.features_list   = [12, 24]
        base.text_mood       = 'learnable'
        base.prompt_strategy = 'tradeoff'
        base.N               = 4
        base.n_ctx           = 4
        base.partial         = 0.8
        base.setup           = 'few'

        def _seg_map(seg_normal, seg_ot, nlayers, img_size):
            maps = []
            for layer in range(nlayers):
                logit = seg_normal[layer] + seg_ot[layer]
                B, L, C = logit.shape; H = int(np.sqrt(L))
                interp = F.interpolate(logit.permute(0, 2, 1).view(B, C, H, H),
                                       size=img_size, mode='bicubic', align_corners=True)
                interp = torch.softmax(interp, dim=1)
                maps.append(interp[:, 1, :, :])
            return torch.stack(maps).sum(dim=0)

        @torch.no_grad()
        def score(model, loader, text_chooser, nlayers, img_size=240):
            text_OT, text_normal = text_chooser()
            labels, masks, maps, det_all = [], [], [], []
            t0, n = time.perf_counter(), 0
            for batch in loader:
                image, y, mask = batch[0], batch[1], batch[2]  # MADPOT ds yields (img,y,mask,modal)
                image = image.to(DEVICE); n += image.shape[0]
                with torch.cuda.amp.autocast():
                    scores_normal, scores_OT, seg_normal, seg_ot = model(image, text_OT, text_normal)
                    det = torch.zeros(image.size(0), device=DEVICE)
                    for layer in range(nlayers):
                        sn = torch.softmax(scores_normal[layer], dim=-1).mean(dim=1)[:, 1]
                        so = torch.softmax(scores_OT[layer], dim=-1)[:, 1]
                        det += sn + so
                    smap = _seg_map(seg_normal, seg_ot, nlayers, img_size)
                maps.append(smap.float().cpu().numpy())
                masks.append(mask.squeeze(1).cpu().numpy())
                labels.append(np.asarray(y).reshape(-1))
                det_all.append(det.float().cpu().numpy())
            dt = time.perf_counter() - t0
            maps = np.concatenate(maps, 0)
            masks = (np.concatenate(masks, 0) > 0.5).astype(np.int_)
            labels = np.concatenate(labels, 0).astype(np.int_)
            det_all = np.concatenate(det_all, 0)
            maps = (maps - maps.min()) / (1e-4 + maps.max() - maps.min())
            img = (det_all - det_all.min()) / (1e-4 + det_all.max() - det_all.min())
            return labels, img, masks, maps, (n / dt if dt > 0 else 0.0)

        def build_and_load(a):
            model = CLIP_Inplanted(a, clip_model=clip_model).to(DEVICE); model.eval()
            text_chooser = PromptChooser(clip_model, a, DEVICE); text_chooser.eval()
            ck = torch.load(os.path.join(CKPT, f'{a.obj}.pth'), map_location=DEVICE)
            # ckpt keys: det_adapters, prompt_maker_OT_N, prompt_maker_OT_AB
            # (save_prompt stores the .prompt_learner state dicts of each OT maker)
            model.det_adapters.load_state_dict(ck['det_adapters'])
            text_chooser.prompt_maker_OT_normal.prompt_learner.load_state_dict(ck['prompt_maker_OT_N'])
            text_chooser.prompt_maker_OT_abnormal.prompt_learner.load_state_dict(ck['prompt_maker_OT_AB'])
            return model, text_chooser

    # ---- iterate categories ----
    datasets = args.datasets or list(GROUPS)
    for ds_name in [d for d in GROUPS if d in datasets]:
        cats = [c for c in GROUPS[ds_name] if (not args.cats or c in args.cats)]
        if args.limit: cats = cats[:args.limit]
        for cat in cats:
            ckpath = os.path.join(CKPT, f'{cat}.pth')
            if not os.path.exists(ckpath):
                print(f"[{METHOD}] {ds_name}/{cat}: NO CKPT -> null")
                _merge_save(args.out, METHOD, ds_name, cat, None); continue
            try:
                print(f"[{METHOD}] {ds_name}/{cat}: loading {ckpath}")
                a = copy.deepcopy(base); a.obj = cat; setup_seed(a.seed)
                ds = IndustrialDataset(a.data_path, a.obj, a.img_size, a.shot, a.iterate)
                loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size,
                                                     shuffle=False, num_workers=4, pin_memory=True)
                if which == 'madclip':
                    model, tc, ld = build_and_load(a)
                    lab, img, mk, sm, tp = score(model, loader, tc, ld)
                    del model, tc, ld
                else:
                    model, tc = build_and_load(a)
                    lab, img, mk, sm, tp = score(model, loader, tc, len(a.features_list), a.img_size)
                    del model, tc
                r = evaluate_all(METHOD, ds_name, cat, lab, img, mk, sm,
                                 throughput=tp, aupro_thresholds=100)
                print(f"    AUROC={r.image_auroc:.1f} pAUROC={r.pixel_auroc:.1f} "
                      f"pAP={r.pap:.1f} AU-PRO={r.au_pro:.1f} SegF1={r.seg_f1:.1f}")
                _merge_save(args.out, METHOD, ds_name, cat, _metrics(r))
                gc.collect(); torch.cuda.is_available() and torch.cuda.empty_cache()
            except Exception:
                print(f"  ERROR {METHOD} {ds_name}/{cat}:"); traceback.print_exc()
                gc.collect(); torch.cuda.is_available() and torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', required=True, choices=['main4', 'madclip', 'madpot'])
    ap.add_argument('--out', default=os.path.join(PROJECT_ROOT, 'results', 'repro_eval.json'))
    ap.add_argument('--methods', nargs='*', default=None, help='subset of main4 method names')
    ap.add_argument('--datasets', nargs='*', default=None, help='subset of {MVTec AD, VisA, BTAD}')
    ap.add_argument('--cats', nargs='*', default=None, help='explicit category whitelist')
    ap.add_argument('--limit', type=int, default=0, help='first N categories per dataset (smoke test)')
    args = ap.parse_args()
    args.out = os.path.abspath(args.out)
    print(f"== repro group={args.group}  out={args.out} ==")
    if args.group == 'main4':
        run_main4(args)
    else:
        run_clip_method(args, args.group)
    print("== done ==")


if __name__ == '__main__':
    import time  # noqa: E402  (used inside group fns)
    main()
