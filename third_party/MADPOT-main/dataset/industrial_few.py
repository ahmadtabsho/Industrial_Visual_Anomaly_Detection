import os
import csv
import random
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


# ---------------------------------------------------------------------------
# Per-CATEGORY granularity for the industrial benchmarks, adapted to MADPOT's
# multimodal loader interface (every sample carries a `modal` = its category,
# and the few-shot tensors come with parallel `*_modal` lists).
#
# MADPOT's CLASS_INDEX encodes seg availability by SIGN: >= 0 means a pixel mask
# exists (segmentation + detection); < 0 means detection only. All industrial
# categories have masks, so every category maps to 0.
# ---------------------------------------------------------------------------
MVTEC_CLASSES = ['bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut',
                 'leather', 'metal_nut', 'pill', 'screw', 'tile', 'toothbrush',
                 'transistor', 'wood', 'zipper']
BTAD_CLASSES = ['01', '02', '03']
VISA_CLASSES = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum',
                'macaroni1', 'macaroni2', 'pcb1', 'pcb2', 'pcb3', 'pcb4',
                'pipe_fryum']

CLASS_NAMES = MVTEC_CLASSES + BTAD_CLASSES + VISA_CLASSES
CLASS_INDEX = {name: 0 for name in CLASS_NAMES}   # >= 0 -> mask available

_IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp')
_MVTEC_DIR = 'mvtec-ad'
_BTAD_DIR = os.path.join('BTAD', 'BTech_Dataset_transformed')
_VISA_DIR = 'VisA_anomaly_detection'
_VISA_CSV = os.path.join('split_csv', '1cls.csv')


def _dataset_of(class_name):
    if class_name in MVTEC_CLASSES:
        return 'mvtec'
    if class_name in BTAD_CLASSES:
        return 'btad'
    if class_name in VISA_CLASSES:
        return 'visa'
    raise ValueError(f'unknown industrial category: {class_name}')


def _list_images(directory):
    if not os.path.isdir(directory):
        return []
    files = [f for f in os.listdir(directory) if f.lower().endswith(_IMG_EXT)]
    return sorted(os.path.join(directory, f) for f in files)


def _find_mask(mask_dir, stem):
    """Resolve a mask by stem regardless of extension (BTAD 03 masks are .bmp)."""
    for f in os.listdir(mask_dir):
        if os.path.splitext(f)[0] == stem and f.lower().endswith(_IMG_EXT):
            return os.path.join(mask_dir, f)
    raise FileNotFoundError(f'no mask for stem {stem!r} in {mask_dir}')


class IndustrialDataset(Dataset):
    """MADPOT few-shot loader for MVTec AD / BTAD / VisA, matching the public
    interface of MADPOT's medical ``MedDataset``:

        __getitem__ -> (x_img [3,H,W], y, mask [1,H,W], modal)
        .fewshot_norm_img    [shot,3,H,W]   .fewshot_norm_modal    [shot]
        .fewshot_abnorm_img  [shot,3,H,W]   .fewshot_abnorm_modal  [shot]
        .fewshot_abnorm_mask [shot,1,H,W]

    `modal` is always the category name. Few-shot NORMAL support is drawn from
    the train split; few-shot ABNORMAL support (+ masks) is held out from the
    test anomalies and excluded from the evaluation set.
    """

    def __init__(self,
                 dataset_path='/home/tab/Desktop/VeronaUniversity/CV_DL_Project/datasets/',
                 class_name='bottle',
                 resize=240,
                 shot=4,
                 iterate=0):
        assert class_name in CLASS_NAMES, 'class_name: {}, should be in {}'.format(class_name, CLASS_NAMES)
        assert shot > 0, 'shot number : {}, should be positive integer'.format(shot)

        self.dataset_root = dataset_path
        self.resize = resize
        self.shot = shot
        self.iterate = iterate
        self.class_name = class_name
        self.dataset = _dataset_of(class_name)
        self.seg_flag = CLASS_INDEX[class_name]

        self.transform_x = transforms.Compose([
            transforms.Resize((resize, resize), Image.BICUBIC),
            transforms.ToTensor(),
        ])
        self.transform_mask = transforms.Compose([
            transforms.Resize((resize, resize), Image.NEAREST),
            transforms.ToTensor(),
        ])

        self._train_normals, self._test_normals, self._test_anomalies = self._collect_raw()

        self._heldout_abnorm = set()
        self.fewshot_norm_img, self.fewshot_norm_modal = self.get_few_normal()
        self.fewshot_abnorm_img, self.fewshot_abnorm_mask, self.fewshot_abnorm_modal = self.get_few_abnormal()

        self.x, self.y, self.mask, self.modal = self._build_test_set()

    # ------------------------------------------------------------------ #
    # Native-layout collectors
    # ------------------------------------------------------------------ #
    def _collect_raw(self):
        if self.dataset == 'mvtec':
            return self._collect_mvtec()
        if self.dataset == 'btad':
            return self._collect_btad()
        return self._collect_visa()

    def _collect_mvtec(self):
        root = os.path.join(self.dataset_root, _MVTEC_DIR, self.class_name)
        train_normals = _list_images(os.path.join(root, 'train', 'good'))
        test_normals = _list_images(os.path.join(root, 'test', 'good'))
        test_anomalies = []
        test_dir = os.path.join(root, 'test')
        for defect in sorted(os.listdir(test_dir)):
            if defect == 'good' or not os.path.isdir(os.path.join(test_dir, defect)):
                continue
            for img in _list_images(os.path.join(test_dir, defect)):
                stem = os.path.splitext(os.path.basename(img))[0]
                mask = os.path.join(root, 'ground_truth', defect, f'{stem}_mask.png')
                test_anomalies.append((img, mask))
        return train_normals, test_normals, test_anomalies

    def _collect_btad(self):
        root = os.path.join(self.dataset_root, _BTAD_DIR, self.class_name)
        train_normals = _list_images(os.path.join(root, 'train', 'ok'))
        test_normals = _list_images(os.path.join(root, 'test', 'ok'))
        gt_dir = os.path.join(root, 'ground_truth', 'ko')
        test_anomalies = []
        for img in _list_images(os.path.join(root, 'test', 'ko')):
            stem = os.path.splitext(os.path.basename(img))[0]
            test_anomalies.append((img, _find_mask(gt_dir, stem)))
        return train_normals, test_normals, test_anomalies

    def _collect_visa(self):
        visa_root = os.path.join(self.dataset_root, _VISA_DIR)
        csv_path = os.path.join(visa_root, _VISA_CSV)
        train_normals, test_normals, test_anomalies = [], [], []
        with open(csv_path, 'r', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                if row['object'] != self.class_name:
                    continue
                img = os.path.join(visa_root, row['image'])
                if row['split'] == 'train':
                    if row['label'] == 'normal':
                        train_normals.append(img)
                elif row['label'] == 'normal':
                    test_normals.append(img)
                else:
                    mask = os.path.join(visa_root, row['mask']) if row['mask'] else None
                    test_anomalies.append((img, mask))
        return sorted(train_normals), sorted(test_normals), sorted(test_anomalies)

    # ------------------------------------------------------------------ #
    # Few-shot selection
    # ------------------------------------------------------------------ #
    def _select_indices(self, n, tag):
        assert n >= self.shot, (
            f'{self.class_name}: need {self.shot} {tag} samples but only {n} available')
        if self.iterate < 0:
            chosen = random.sample(range(n), self.shot)
            print(f'{self.class_name} {tag}: {chosen}')
            return chosen
        rng = random.Random(f'{self.class_name}|{self.shot}|{self.iterate}|{tag}')
        return rng.sample(range(n), self.shot)

    def get_few_normal(self):
        idx = self._select_indices(len(self._train_normals), 'normal')
        imgs, modal = [], []
        for i in idx:
            image = Image.open(self._train_normals[i]).convert('RGB')
            imgs.append(self.transform_x(image).unsqueeze(0))
            modal.append(self.class_name)
        return torch.cat(imgs), modal

    def get_few_abnormal(self):
        idx = self._select_indices(len(self._test_anomalies), 'abnormal')
        imgs, masks, modal = [], [], []
        for i in idx:
            img_path, mask_path = self._test_anomalies[i]
            self._heldout_abnorm.add(img_path)
            image = Image.open(img_path).convert('RGB')
            imgs.append(self.transform_x(image).unsqueeze(0))
            mask = Image.open(mask_path).convert('L')
            mask = (self.transform_mask(mask) > 0).float()
            masks.append(mask.unsqueeze(0))
            modal.append(self.class_name)
        return torch.cat(imgs), torch.cat(masks), modal

    # ------------------------------------------------------------------ #
    # Evaluation set
    # ------------------------------------------------------------------ #
    def _build_test_set(self):
        x, y, mask, modal = [], [], [], []
        for img in self._test_normals:
            x.append(img); y.append(0); mask.append(None); modal.append(self.class_name)
        for img, m in self._test_anomalies:
            if img in self._heldout_abnorm:
                continue
            x.append(img); y.append(1); mask.append(m); modal.append(self.class_name)
        assert len(x) == len(y) == len(modal), 'number of x, y and modal should be same'
        return x, y, mask, modal

    # ------------------------------------------------------------------ #
    # Dataset protocol
    # ------------------------------------------------------------------ #
    def __getitem__(self, idx):
        x, y, mask, modal = self.x[idx], self.y[idx], self.mask[idx], self.modal[idx]
        x = Image.open(x).convert('RGB')
        x_img = self.transform_x(x)

        if self.seg_flag < 0:
            return x_img, y, torch.zeros([1, self.resize, self.resize]), modal

        if mask is None:
            mask = torch.zeros([1, self.resize, self.resize])
            y = 0
        else:
            mask = Image.open(mask).convert('L')
            mask = (self.transform_mask(mask) > 0).float()
            y = 1
        return x_img, y, mask, modal

    def __len__(self):
        return len(self.x)
