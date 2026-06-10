"""Visualisation utilities for anomaly maps, comparison grids, and metric plots."""
from typing import List, Optional
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def _denorm(img: torch.Tensor) -> np.ndarray:
    """Denormalise ImageNet-normalised tensor → uint8 numpy."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img  = img.cpu() * std + mean
    return (img.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)


def plot_anomaly_map(
    image:     torch.Tensor,    # (3, H, W)
    score_map: torch.Tensor,    # (1, H, W)
    gt_mask:   Optional[torch.Tensor] = None,  # (1, H, W) binary
    title:     str = "",
    save_path: Optional[str] = None,
    ax=None,
):
    """Overlays anomaly heatmap on original image."""
    img_np  = _denorm(image)
    smap_np = score_map.squeeze().cpu().numpy()
    smap_np = (smap_np - smap_np.min()) / (smap_np.max() - smap_np.min() + 1e-8)

    n_cols = 3 if gt_mask is not None else 2
    if ax is None:
        fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))
    else:
        axes = ax

    axes[0].imshow(img_np);  axes[0].set_title("Input"); axes[0].axis("off")
    axes[1].imshow(img_np)
    im = axes[1].imshow(smap_np, cmap="jet", alpha=0.5)
    axes[1].set_title("Anomaly Map"); axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046)

    if gt_mask is not None:
        axes[2].imshow(gt_mask.squeeze().cpu().numpy(), cmap="gray")
        axes[2].set_title("GT Mask"); axes[2].axis("off")

    if title:
        plt.suptitle(title, fontsize=12)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    if ax is None:
        plt.show()
        plt.close()


def plot_comparison_grid(
    images:      List[torch.Tensor],   # each (3, H, W)
    score_maps:  List[torch.Tensor],   # each (1, H, W)
    gt_masks:    Optional[List[torch.Tensor]] = None,
    method_name: str = "",
    save_path:   Optional[str] = None,
    n_show:      int = 5,
):
    """Shows n_show examples: image | anomaly map | gt mask."""
    n_show = min(n_show, len(images))
    n_cols = 3 if gt_masks else 2
    fig, axes = plt.subplots(n_show, n_cols, figsize=(4 * n_cols, 4 * n_show))
    if n_show == 1:
        axes = axes[np.newaxis, :]

    for i in range(n_show):
        plot_anomaly_map(
            images[i], score_maps[i],
            gt_masks[i] if gt_masks else None,
            ax=axes[i],
        )
    if method_name:
        fig.suptitle(method_name, fontsize=14, y=1.01)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.show()
    plt.close()


def plot_metric_bars(
    results:   dict,   # {method_name: EvaluationResults}
    metrics:   List[str] = ("image_auroc", "pixel_auroc", "au_pro", "pap", "dsc"),
    title:     str = "Method Comparison",
    save_path: Optional[str] = None,
):
    """Grouped bar chart comparing methods across metrics."""
    import pandas as pd
    import seaborn as sns

    methods = list(results.keys())
    data = []
    for method, res in results.items():
        for metric in metrics:
            data.append({
                "Method": method,
                "Metric": metric.upper().replace("_", "-"),
                "Value":  getattr(res, metric, 0.0),
            })

    df = pd.DataFrame(data)
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(df, x="Metric", y="Value", hue="Method", ax=ax)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Score (%)")
    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1, 1))
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.show()
    plt.close()
