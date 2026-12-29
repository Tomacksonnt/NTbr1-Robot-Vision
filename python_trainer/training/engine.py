"""Training engine with AMP, Model EMA, safe checkpointing, and hard-negative mining."""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .augmentations import b2_collate_fn


@dataclass
class TrainConfig:
    """Configuration parameters for B2Trainer."""

    epochs: int = 10
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 5e-4
    warmup_epochs: int = 1
    amp: bool = True
    grad_clip_norm: float = 10.0
    close_mosaic_ratio: float = 0.30
    hard_neg_interval: int = 5
    hard_neg_conf_thresh: float = 0.30
    device: str = "cpu"
    output_dir: Path = Path("runs/train")
    seed: int = 42


class ModelEMA:
    """Exponential Moving Average (EMA) wrapper for model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.999, tau: float = 2000.0) -> None:
        self.ema = copy.deepcopy(model).eval()
        for param in self.ema.parameters():
            param.requires_grad_(False)
        self.decay = float(decay)
        self.tau = float(tau)
        self.updates: int = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / max(self.tau, 1.0)))
        msd = model.state_dict()
        for key, value in self.ema.state_dict().items():
            if value.dtype.is_floating_point:
                value.mul_(d).add_(msd[key].detach(), alpha=1.0 - d)
            else:
                value.copy_(msd[key])

    def state_dict(self) -> dict[str, Any]:
        return {
            "ema_state": self.ema.state_dict(),
            "updates": self.updates,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.ema.load_state_dict(state["ema_state"])
        self.updates = int(state.get("updates", 0))


class B2Trainer:
    """Full training orchestrator for B2Detector with hard-negative mining and safe resume."""

    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        train_dataset: Any,
        val_dataset: Any | None,
        config: TrainConfig,
    ) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self._set_seed(config.seed)

        self.model = model.to(self.device)
        self.loss_fn = loss_fn.to(self.device)
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.use_amp = bool(config.amp and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp) if hasattr(torch, "amp") else None

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        self.scheduler = self._build_scheduler()
        self.ema = ModelEMA(self.model)

        self.best_metric: float = float("inf")
        self.hard_negative_paths: set[str] = set()

    @staticmethod
    def _set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _build_scheduler(self) -> torch.optim.lr_scheduler.LambdaLR:
        total_epochs = max(1, int(self.config.epochs))
        warmup_epochs = max(0, min(int(self.config.warmup_epochs), total_epochs - 1))

        def lr_lambda(epoch: int) -> float:
            if warmup_epochs > 0 and epoch < warmup_epochs:
                return float(epoch + 1) / float(warmup_epochs + 1)
            denom = max(1, total_epochs - warmup_epochs)
            progress = float(epoch - warmup_epochs) / float(denom)
            progress = min(max(progress, 0.0), 1.0)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    @torch.no_grad()
    def _mine_hard_negatives(self) -> int:
        """Scan negative/background samples for high-confidence false positives."""
        datasets = [ds for ds in (self.train_dataset, self.val_dataset) if ds is not None]
        if not datasets:
            return len(self.hard_negative_paths)

        prev_training = self.model.training
        prev_export = False
        if hasattr(self.model, "head") and hasattr(self.model.head, "export_mode"):
            prev_export = bool(self.model.head.export_mode)
            self.model.set_export_mode(True)

        self.model.eval()
        newly_added = 0
        try:
            for ds in datasets:
                loader = DataLoader(
                    ds,
                    batch_size=max(1, self.config.batch_size),
                    shuffle=False,
                    num_workers=0,
                    collate_fn=b2_collate_fn,
                )
                for batch in loader:
                    neg_flags = batch["is_negative"]
                    if not bool(neg_flags.any().item()):
                        continue
                    images = batch["images"].to(self.device, non_blocking=True)
                    preds = self.model(images)  # (B, 4 + C, N)
                    if not isinstance(preds, torch.Tensor) or preds.shape[1] <= 4:
                        continue
                    cls_scores = preds[:, 4:, :]
                    max_scores = cls_scores.amax(dim=(1, 2))
                    for idx, is_neg in enumerate(neg_flags.tolist()):
                        if is_neg and float(max_scores[idx].item()) > self.config.hard_neg_conf_thresh:
                            img_path = str(batch["image_paths"][idx])
                            if img_path not in self.hard_negative_paths:
                                self.hard_negative_paths.add(img_path)
                                newly_added += 1
        finally:
            if hasattr(self.model, "head") and hasattr(self.model.head, "export_mode"):
                self.model.set_export_mode(prev_export)
            self.model.train(prev_training)

        return newly_added

    def save_checkpoint(self, path: str | Path, epoch: int, best_metric: float) -> Path:
        """Save a weights_only-safe checkpoint containing only tensors and primitive types."""
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "epoch": int(epoch),
            "best_metric": float(best_metric),
            "model": self.model.state_dict(),
            "ema": self.ema.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "hard_negative_paths": sorted(self.hard_negative_paths),
        }
        tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
        torch.save(payload, str(tmp_path))
        tmp_path.replace(ckpt_path)
        return ckpt_path

    def resume(self, checkpoint_path: str | Path) -> int:
        """Safely restore training state using torch.load(..., weights_only=True)."""
        ckpt = torch.load(str(checkpoint_path), map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model"])
        if "ema" in ckpt:
            self.ema.load_state_dict(ckpt["ema"])
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        self.best_metric = float(ckpt.get("best_metric", float("inf")))
        self.hard_negative_paths = set(str(p) for p in ckpt.get("hard_negative_paths", []))
        return int(ckpt.get("epoch", -1)) + 1

    def _run_epoch(self, loader: DataLoader) -> dict[str, float]:
        self.model.train()
        if hasattr(self.model, "set_export_mode"):
            self.model.set_export_mode(False)

        totals = {"total": 0.0, "box": 0.0, "cls": 0.0, "dfl": 0.0}
        steps = 0

        for batch in loader:
            images = batch["images"].to(self.device, non_blocking=True)
            gt_labels = batch["gt_labels"].to(self.device, non_blocking=True)
            gt_bboxes = batch["gt_bboxes"].to(self.device, non_blocking=True)
            mask_gt = batch["mask_gt"].to(self.device, non_blocking=True)
            neg_flags = batch["is_negative"]
            image_paths = batch["image_paths"]

            hard_neg_tensor = torch.tensor(
                [
                    bool(neg_flags[i].item()) and str(image_paths[i]) in self.hard_negative_paths
                    for i in range(len(image_paths))
                ],
                dtype=torch.bool,
                device=self.device,
            )
            is_hard_neg = hard_neg_tensor if bool(hard_neg_tensor.any().item()) else None

            self.optimizer.zero_grad(set_to_none=True)

            if self.use_amp:
                with torch.amp.autocast("cuda", enabled=True):
                    feats = self.model(images)
                    loss, parts = self.loss_fn(feats, gt_labels, gt_bboxes, mask_gt, is_hard_negative=is_hard_neg)
                assert self.scaler is not None
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                feats = self.model(images)
                loss, parts = self.loss_fn(feats, gt_labels, gt_bboxes, mask_gt, is_hard_negative=is_hard_neg)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                self.optimizer.step()

            self.ema.update(self.model)

            totals["total"] += float(loss.detach().item())
            for key in ("box", "cls", "dfl"):
                if key in parts:
                    totals[key] += float(parts[key].item())
            steps += 1

        if steps == 0:
            return totals
        return {k: v / steps for k, v in totals.items()}

    def train(self, start_epoch: int = 0) -> dict[str, Any]:
        """Run training from start_epoch through config.epochs - 1."""
        loader = DataLoader(
            self.train_dataset,
            batch_size=max(1, int(self.config.batch_size)),
            shuffle=True,
            num_workers=0,
            collate_fn=b2_collate_fn,
        )
        close_mosaic_epoch = int(math.floor(self.config.epochs * (1.0 - self.config.close_mosaic_ratio)))
        mosaic_closed = False
        history: list[dict[str, Any]] = []

        best_pt = self.output_dir / "best.pt"
        last_pt = self.output_dir / "last.pt"

        for epoch in range(int(start_epoch), int(self.config.epochs)):
            if not mosaic_closed and epoch >= close_mosaic_epoch:
                if hasattr(self.train_dataset, "close_mosaic"):
                    self.train_dataset.close_mosaic()
                mosaic_closed = True

            if (
                epoch >= close_mosaic_epoch
                and self.config.hard_neg_interval > 0
                and (epoch - close_mosaic_epoch) % self.config.hard_neg_interval == 0
            ):
                self._mine_hard_negatives()

            metrics = self._run_epoch(loader)
            lr_now = float(self.optimizer.param_groups[0]["lr"])
            self.scheduler.step()

            record = {
                "epoch": epoch,
                "lr": lr_now,
                "hard_negative_count": len(self.hard_negative_paths),
                **metrics,
            }
            history.append(record)

            current_loss = float(metrics["total"])
            if current_loss <= self.best_metric:
                self.best_metric = current_loss
                self.save_checkpoint(best_pt, epoch, self.best_metric)

            self.save_checkpoint(last_pt, epoch, self.best_metric)

        return {
            "history": history,
            "best_loss": self.best_metric,
            "best_checkpoint": str(best_pt),
            "last_checkpoint": str(last_pt),
            "hard_negative_count": len(self.hard_negative_paths),
        }


__all__ = ["TrainConfig", "ModelEMA", "B2Trainer"]
