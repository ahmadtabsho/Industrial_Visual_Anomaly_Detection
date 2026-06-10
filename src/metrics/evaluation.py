"""
Unified evaluation harness — all metrics used in the project.

Metrics:
  - Image-level AUROC
  - Pixel-level AU-PRO  (per-region overlap, MVTec standard)
  - Pixel-level AP / pAP  (Average Precision — primary segmentation metric)
  - DSC  (Dice Similarity Coefficient at optimal threshold)
  - SegF1  (F1 at optimal threshold)
  - Inference throughput (images/second)
"""
from dataclasses import dataclass, field
from typing import List, Optional, Dict
import time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from skimage.measure import label as label_connected


@dataclass
class EvaluationResults:
    method:         str   = ""
    dataset:        str   = ""
    category:       str   = "all"
    image_auroc:    float = 0.0
    pixel_auroc:    float = 0.0
    au_pro:         float = 0.0
    pap:            float = 0.0
    dsc:            float = 0.0
    seg_f1:         float = 0.0
    throughput:     float = 0.0   # images/sec
    per_category:   Dict  = field(default_factory=dict)

    def __str__(self):
        return (
            f"[{self.method}] {self.dataset}/{self.category}\n"
            f"  Image AUROC : {self.image_auroc:.2f}%\n"
            f"  Pixel AUROC : {self.pixel_auroc:.2f}%\n"
            f"  AU-PRO      : {self.au_pro:.2f}%\n"
            f"  pAP         : {self.pap:.2f}%\n"
            f"  DSC         : {self.dsc:.2f}%\n"
            f"  SegF1       : {self.seg_f1:.2f}%\n"
            f"  Throughput  : {self.throughput:.1f} img/s"
        )


def compute_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Image-level AUROC. labels: (N,) int, scores: (N,) float."""
    if len(np.unique(labels)) < 2:
        return 0.0
    return roc_auc_score(labels, scores) * 100.0


def compute_pap(masks_gt: np.ndarray, score_maps: np.ndarray) -> float:
    """
    Pixel-level Average Precision.
    masks_gt : (N, H, W) binary {0,1}
    score_maps: (N, H, W) float anomaly scores
    """
    gt_flat    = masks_gt.flatten().astype(int)
    score_flat = score_maps.flatten()
    if gt_flat.sum() == 0:
        return 0.0
    return average_precision_score(gt_flat, score_flat) * 100.0


def compute_aupro(
    masks_gt: np.ndarray,
    score_maps: np.ndarray,
    max_fpr: float = 0.3,
    num_thresholds: int = 200,
) -> float:
    """
    Pixel-level AU-PRO: Area Under Per-Region Overlap curve up to max_fpr.
    Follows the MVTec evaluation protocol.

    masks_gt  : (N, H, W) binary {0,1}
    score_maps: (N, H, W) float

    The threshold sweep is taken over **quantiles of the score distribution**
    rather than linearly between min and max. AU-PRO is a ranking-based curve
    (like AUROC) and must be invariant to any monotonic rescaling of the score
    map; a linear min..max sweep is NOT — for heavily skewed/saturated maps it
    places almost every threshold in empty score space and collapses the curve
    to ~0 even for a perfect detector. The quantile sweep restores invariance.
    The curve is also anchored at FPR=0 and interpolated to exactly max_fpr so
    the normalisation (÷max_fpr) is correct regardless of sweep granularity.
    """
    masks_bool = masks_gt.astype(bool)
    if masks_bool.sum() == 0:
        return 0.0

    neg_scores = score_maps[~masks_bool].ravel()
    n_neg      = neg_scores.size
    if n_neg == 0:
        return 0.0

    # collect the pixel scores of each connected anomaly region (one array/region)
    region_scores = []
    for i in range(len(masks_bool)):
        regions = label_connected(masks_bool[i])
        smap_i  = score_maps[i]
        for region_id in range(1, regions.max() + 1):
            region_scores.append(np.sort(smap_i[regions == region_id]))
    if not region_scores:
        return 0.0

    # thresholds from the score distribution (skew-invariant sweep)
    quantiles  = np.linspace(0.0, 1.0, num_thresholds)
    thresholds = np.unique(np.quantile(score_maps, quantiles))

    # FPR(t) = fraction of normal pixels with score >= t  (vectorised via searchsorted)
    neg_sorted = np.sort(neg_scores)
    fpr = (n_neg - np.searchsorted(neg_sorted, thresholds, side='left')) / n_neg

    # PRO(t) = mean over regions of (fraction of region pixels with score >= t)
    pro = np.zeros(thresholds.shape, dtype=np.float64)
    for rs in region_scores:
        nr  = rs.size
        cnt = nr - np.searchsorted(rs, thresholds, side='left')
        pro += cnt / nr
    pro /= len(region_scores)

    # sort by FPR ascending, restrict to <= max_fpr, anchor at (0,0) & at max_fpr
    order = np.argsort(fpr)
    fpr, pro = fpr[order], pro[order]
    keep = fpr <= max_fpr
    fprs_trim, pros_trim = fpr[keep], pro[keep]
    if fprs_trim.size == 0 or fprs_trim[0] > 0:
        fprs_trim = np.insert(fprs_trim, 0, 0.0)
        pros_trim = np.insert(pros_trim, 0, 0.0)
    if fprs_trim[-1] < max_fpr:
        pro_at_max = np.interp(max_fpr, fpr, pro)
        fprs_trim  = np.append(fprs_trim, max_fpr)
        pros_trim  = np.append(pros_trim, pro_at_max)

    aupro = np.trapz(pros_trim, fprs_trim) / max_fpr * 100.0
    return float(np.clip(aupro, 0.0, 100.0))


def _best_f1(masks_gt: np.ndarray, score_maps: np.ndarray, n_thresh: int = 100):
    """Best pixel-level F1 over an n_thresh sweep, and its threshold.

    Vectorised with searchsorted (TP/FP/FN as counts above each threshold) instead
    of an O(n_thresh × n_pixels) Python loop calling sklearn.f1_score — exact, but
    orders of magnitude faster on megapixel score maps.
    """
    gt = masks_gt.flatten().astype(bool)
    sc = score_maps.flatten()
    n_pos = int(gt.sum())
    if n_pos == 0:
        return 0.0, float(sc.min())
    thresholds = np.linspace(sc.min(), sc.max(), n_thresh)
    pos_sorted = np.sort(sc[gt])
    neg_sorted = np.sort(sc[~gt])
    tp = n_pos          - np.searchsorted(pos_sorted, thresholds, side='left')
    fp = neg_sorted.size - np.searchsorted(neg_sorted, thresholds, side='left')
    fn = n_pos - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / denom, 0.0)
    i = int(np.argmax(f1))
    return float(f1[i] * 100.0), float(thresholds[i])


def compute_dsc(masks_gt: np.ndarray, score_maps: np.ndarray) -> float:
    """Dice (DSC) at the F1-optimal threshold. For binary masks Dice == F1, so this
    equals compute_seg_f1 by construction; kept only for backward compatibility."""
    if masks_gt.sum() == 0:
        return 0.0
    return _best_f1(masks_gt, score_maps)[0]


def compute_seg_f1(masks_gt: np.ndarray, score_maps: np.ndarray) -> float:
    """SegF1: F1 at the optimal pixel-level threshold."""
    if masks_gt.sum() == 0:
        return 0.0
    return _best_f1(masks_gt, score_maps)[0]


def compute_throughput(
    model_fn,
    dummy_input: torch.Tensor,
    n_warmup: int = 20,
    n_runs: int = 100,
    device: str = "cuda",
) -> float:
    """Inference throughput in images/second."""
    dummy_input = dummy_input.to(device)
    with torch.no_grad():
        for _ in range(n_warmup):
            model_fn(dummy_input)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            model_fn(dummy_input)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed  = time.perf_counter() - t0
    batch_sz = dummy_input.shape[0]
    return (n_runs * batch_sz) / elapsed


def evaluate_all(
    method:     str,
    dataset:    str,
    category:   str,
    labels:     np.ndarray,      # (N,) image-level labels
    img_scores: np.ndarray,      # (N,) image-level anomaly scores
    masks_gt:   np.ndarray,      # (N, H, W) pixel GT masks
    score_maps: np.ndarray,      # (N, H, W) pixel-level score maps
    throughput: Optional[float] = None,
    aupro_thresholds: int = 100,
) -> EvaluationResults:
    """Compute all metrics and return an EvaluationResults object."""
    res = EvaluationResults(method=method, dataset=dataset, category=category)

    has_anomalies = masks_gt.sum() > 0

    res.image_auroc = compute_auroc(labels, img_scores)
    if has_anomalies:
        res.pixel_auroc = compute_auroc(masks_gt.flatten(), score_maps.flatten())
        res.pap         = compute_pap(masks_gt, score_maps)
        res.au_pro      = compute_aupro(masks_gt, score_maps,
                                        num_thresholds=aupro_thresholds)
        res.dsc         = compute_dsc(masks_gt, score_maps)
        res.seg_f1      = compute_seg_f1(masks_gt, score_maps)
    res.throughput  = throughput or 0.0

    return res


def evaluate_per_category(
    method: str,
    dataset: str,
    labels_dict:     Dict[str, np.ndarray],
    scores_dict:     Dict[str, np.ndarray],
    masks_dict:      Dict[str, np.ndarray],
    score_maps_dict: Dict[str, np.ndarray],
) -> EvaluationResults:
    """
    Run evaluate_all per category and aggregate.
    All dicts keyed by category name.
    """
    per_cat: Dict[str, EvaluationResults] = {}
    all_labels, all_scores     = [], []
    all_masks,  all_score_maps = [], []

    for cat in sorted(labels_dict):
        r = evaluate_all(
            method, dataset, cat,
            labels_dict[cat], scores_dict[cat],
            masks_dict[cat],  score_maps_dict[cat],
        )
        per_cat[cat] = r
        all_labels.append(labels_dict[cat])
        all_scores.append(scores_dict[cat])
        all_masks.append(masks_dict[cat])
        all_score_maps.append(score_maps_dict[cat])

    agg = evaluate_all(
        method, dataset, "all",
        np.concatenate(all_labels),
        np.concatenate(all_scores),
        np.concatenate(all_masks),
        np.concatenate(all_score_maps),
    )
    agg.per_category = per_cat
    return agg
