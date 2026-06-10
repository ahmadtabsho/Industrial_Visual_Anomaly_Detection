"""
Generic training loop used by all methods in Phase 1.
Supports:
  - Wandb/TensorBoard logging
  - Learning rate scheduling
  - Checkpoint saving/loading
  - Early stopping via validation AUROC
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Callable, Dict
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


@dataclass
class TrainerConfig:
    method:         str   = "kaist"
    category:       str   = "bottle"
    output_dir:     str   = "results"
    n_iterations:   int   = 50000
    batch_size:     int   = 8
    lr:             float = 2e-3
    weight_decay:   float = 1e-4
    log_every:      int   = 500
    save_every:     int   = 5000
    device:         str   = "cuda"
    use_wandb:      bool  = False
    run_name:       str   = ""


class Trainer:
    """
    Training harness for all anomaly detection methods.

    Usage:
        trainer = Trainer(model, config)
        trainer.train(train_loader, val_loader=None)
    """
    def __init__(self, model: nn.Module, config: TrainerConfig):
        self.model  = model.to(config.device)
        self.config = config
        self.device = config.device
        self.global_step = 0
        self.best_auroc  = 0.0

        self.out_dir = Path(config.output_dir) / config.method / config.category
        self.out_dir.mkdir(parents=True, exist_ok=True)

        if config.use_wandb:
            import wandb
            wandb.init(project="anomaly-detection", name=config.run_name or
                       f"{config.method}_{config.category}", config=vars(config))
            self.wandb = wandb
        else:
            self.wandb = None

    def _make_optimizer(self, params=None):
        if params is None:
            params = filter(lambda p: p.requires_grad, self.model.parameters())
        return torch.optim.AdamW(
            params,
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
            eps=1e-10,
        )

    def train(
        self,
        train_loader: DataLoader,
        val_fn: Optional[Callable] = None,
        extra_loss_fn: Optional[Callable] = None,
    ):
        """
        Main training loop.

        Args:
          train_loader : DataLoader over normal training images
          val_fn       : callable(model) → auroc float, for checkpoint selection
          extra_loss_fn: callable(loss, images) → extra_loss, for Contribution losses
        """
        cfg      = self.config
        opt      = self._make_optimizer()
        sched    = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.n_iterations, eta_min=1e-6)

        train_iter = iter(train_loader)
        self.model.train()

        pbar = tqdm(range(cfg.n_iterations), desc=f"Training {cfg.method}/{cfg.category}")
        running_loss = 0.0

        for step in pbar:
            try:
                images, labels, masks, meta = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                images, labels, masks, meta = next(train_iter)

            # Only normal images in training
            images = images.to(self.device)
            masks  = masks.to(self.device)

            opt.zero_grad()

            out  = self.model(images)
            loss = out if isinstance(out, torch.Tensor) else out.get("loss", out.get("total_loss"))

            if extra_loss_fn is not None:
                extra = extra_loss_fn(loss, images, masks)
                loss  = loss + extra

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                filter(lambda p: p.requires_grad, self.model.parameters()), 1.0
            )
            opt.step()
            sched.step()

            running_loss += loss.item()
            self.global_step += 1

            if step % cfg.log_every == 0:
                avg_loss = running_loss / max(cfg.log_every, 1)
                running_loss = 0.0
                pbar.set_postfix({"loss": f"{avg_loss:.4f}", "lr": f"{sched.get_last_lr()[0]:.2e}"})
                if self.wandb:
                    self.wandb.log({"train/loss": avg_loss, "train/lr": sched.get_last_lr()[0]}, step=step)

            if step % cfg.save_every == 0 and step > 0:
                self._save_checkpoint(step)
                if val_fn is not None:
                    auroc = val_fn(self.model)
                    print(f"\n[step {step}] Val AUROC: {auroc:.2f}%")
                    if auroc > self.best_auroc:
                        self.best_auroc = auroc
                        self._save_checkpoint(step, name="best")
                    if self.wandb:
                        self.wandb.log({"val/auroc": auroc}, step=step)
                self.model.train()

        self._save_checkpoint(cfg.n_iterations, name="final")
        print(f"\nTraining complete. Best AUROC: {self.best_auroc:.2f}%")

    def _save_checkpoint(self, step: int, name: str = ""):
        fname = f"ckpt_step{step:06d}.pt" if not name else f"ckpt_{name}.pt"
        path  = self.out_dir / fname
        torch.save({
            "step":       step,
            "model":      self.model.state_dict(),
            "best_auroc": self.best_auroc,
            "config":     vars(self.config),
        }, path)

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.global_step = ckpt.get("step", 0)
        self.best_auroc  = ckpt.get("best_auroc", 0.0)
        print(f"Loaded checkpoint from {path} (step={self.global_step})")
