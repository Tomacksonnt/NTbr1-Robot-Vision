"""Anchor-free CIoU + DFL + BCE detection loss with Hard-Negative FP penalty for B2-Net."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._assigner import TaskAlignedAssigner, bbox_iou

__all__ = [
    "make_anchors",
    "dist2bbox",
    "bbox2dist",
    "DFLoss",
    "B2DetectionLoss",
]


def make_anchors(
    feats: list[torch.Tensor],
    strides: torch.Tensor,
    grid_cell_offset: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate flattened ``(N, 2)`` grid anchor centers and ``(N, 1)`` stride tensor."""
    anchor_points: list[torch.Tensor] = []
    stride_tensor: list[torch.Tensor] = []

    for i, feat in enumerate(feats):
        _, _, h, w = feat.shape
        device = feat.device
        dtype = feat.dtype

        sx = torch.arange(end=w, device=device, dtype=dtype) + grid_cell_offset
        sy = torch.arange(end=h, device=device, dtype=dtype) + grid_cell_offset
        gy, gx = torch.meshgrid(sy, sx, indexing="ij")

        anchor_points.append(torch.stack((gx, gy), dim=-1).reshape(-1, 2))
        if isinstance(strides, torch.Tensor):
            s_val = strides[i].to(device=device, dtype=dtype)
            stride_tensor.append(torch.ones((h * w, 1), device=device, dtype=dtype) * s_val)
        else:
            stride_tensor.append(
                torch.full((h * w, 1), float(strides[i]), device=device, dtype=dtype)
            )

    return torch.cat(anchor_points, dim=0), torch.cat(stride_tensor, dim=0)


def dist2bbox(
    distance: torch.Tensor,
    anchor_points: torch.Tensor,
    xywh: bool = False,
    dim: int = -1,
) -> torch.Tensor:
    """Decode ``ltrb`` distances from anchor centers into ``xyxy`` or ``xywh`` boxes."""
    lt, rb = distance.chunk(2, dim=dim)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    if xywh:
        c_xy = (x1y1 + x2y2) * 0.5
        wh = x2y2 - x1y1
        return torch.cat((c_xy, wh), dim=dim)
    return torch.cat((x1y1, x2y2), dim=dim)


def bbox2dist(
    anchor_points: torch.Tensor,
    bbox: torch.Tensor,
    reg_max: int,
) -> torch.Tensor:
    """Encode ``xyxy`` boxes into ``ltrb`` distances clamped to ``[0, reg_max - 1.01]``."""
    x1y1, x2y2 = bbox.chunk(2, dim=-1)
    return torch.cat((anchor_points - x1y1, x2y2 - anchor_points), dim=-1).clamp(
        0.0, float(reg_max) - 1.01
    )


class DFLoss(nn.Module):
    """Distribution Focal Loss computing two-point interpolated cross-entropy around target."""

    def __init__(self, reg_max: int = 16) -> None:
        super().__init__()
        self.reg_max = int(reg_max)

    def forward(self, pred_dist: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute per-box DFL loss from discrete logits and continuous ``ltrb`` targets."""
        if (
            pred_dist.ndim == 2
            and target.ndim == 2
            and pred_dist.shape[0] == target.shape[0]
            and pred_dist.shape[1] == target.shape[1] * self.reg_max
        ):
            pred_dist_flat = pred_dist.reshape(-1, self.reg_max)
        else:
            pred_dist_flat = pred_dist.reshape(-1, pred_dist.shape[-1])

        bins = pred_dist_flat.shape[-1]
        target_clamped = target.clamp(0.0, float(bins) - 1.01)
        tl = target_clamped.long()
        tr = tl + 1
        wl = tr.to(target_clamped.dtype) - target_clamped
        wr = 1.0 - wl

        loss_l = F.cross_entropy(
            pred_dist_flat, tl.reshape(-1), reduction="none"
        ).view(tl.shape)
        loss_r = F.cross_entropy(
            pred_dist_flat, tr.reshape(-1), reduction="none"
        ).view(tl.shape)
        return (loss_l * wl + loss_r * wr).mean(dim=-1, keepdim=True)


class B2DetectionLoss(nn.Module):
    """Composite CIoU + BCE + DFL loss supporting empty batches and Hard-Negative penalties."""

    strides: torch.Tensor
    proj: torch.Tensor

    def __init__(
        self,
        num_classes: int,
        reg_max: int = 16,
        strides: Sequence[int] = (8, 16, 32),
        box_gain: float = 7.5,
        cls_gain: float = 0.5,
        dfl_gain: float = 1.5,
        fp_penalty_weight: float = 2.0,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes}.")
        if reg_max <= 0:
            raise ValueError(f"reg_max must be positive, got {reg_max}.")

        self.num_classes = int(num_classes)
        self.reg_max = int(reg_max)
        self.no = self.num_classes + 4 * self.reg_max

        self.box_gain = float(box_gain)
        self.cls_gain = float(cls_gain)
        self.dfl_gain = float(dfl_gain)
        self.fp_penalty_weight = float(fp_penalty_weight)

        self.register_buffer(
            "strides", torch.tensor(list(strides), dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "proj", torch.arange(self.reg_max, dtype=torch.float32), persistent=False
        )

        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.assigner = TaskAlignedAssigner(
            topk=10, num_classes=self.num_classes, alpha=0.5, beta=6.0
        )
        self.dfl_loss: DFLoss | None = DFLoss(self.reg_max) if self.reg_max > 1 else None

    def forward(
        self,
        feats: list[torch.Tensor],
        gt_labels: torch.Tensor,
        gt_bboxes: torch.Tensor,
        mask_gt: torch.Tensor,
        is_hard_negative: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute total loss and detached component breakdown from raw training head outputs."""
        batch_size = feats[0].shape[0]
        device = feats[0].device
        dtype = feats[0].dtype

        x_cat = torch.cat([f.view(batch_size, self.no, -1) for f in feats], dim=2)
        pred_distri, pred_scores = x_cat.permute(0, 2, 1).split(
            (4 * self.reg_max, self.num_classes), dim=-1
        )
        num_anchors = pred_scores.shape[1]

        strides = self.strides.to(device=device, dtype=dtype)
        anchor_points, stride_tensor = make_anchors(feats, strides, 0.5)

        proj = self.proj.to(device=device, dtype=pred_distri.dtype)
        pred_dist = (
            pred_distri.view(batch_size, num_anchors, 4, self.reg_max)
            .softmax(dim=-1)
            .matmul(proj)
        )
        pred_bboxes = dist2bbox(pred_dist, anchor_points.unsqueeze(0), xywh=False)

        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).to(dtype=gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        target_scores = target_scores.to(dtype=pred_scores.dtype)
        target_scores_sum = max(target_scores.sum().item(), 1.0)

        cls_bce = self.bce(pred_scores, target_scores)
        if is_hard_negative is not None:
            if is_hard_negative.numel() != batch_size:
                raise ValueError(
                    f"Expected is_hard_negative with {batch_size} elements, "
                    f"got shape {tuple(is_hard_negative.shape)}."
                )
            hn_mask = (
                is_hard_negative.to(device=device).bool().view(batch_size, 1, 1)
            )
            fp_mask = (
                hn_mask
                & (target_scores == 0)
                & (pred_scores.detach().sigmoid() > 0.30)
            )
            cls_bce = torch.where(fp_mask, cls_bce * self.fp_penalty_weight, cls_bce)

        loss_cls = cls_bce.sum() / target_scores_sum

        if fg_mask.sum() > 0:
            target_bboxes_grid = target_bboxes.to(dtype=pred_bboxes.dtype) / stride_tensor
            weight = target_scores.sum(dim=-1)[fg_mask].view(-1, 1)

            iou = bbox_iou(
                pred_bboxes[fg_mask],
                target_bboxes_grid[fg_mask],
                xywh=False,
                CIoU=True,
            ).view(-1, 1)
            loss_box = ((1.0 - iou) * weight).sum() / target_scores_sum

            if self.dfl_loss is not None:
                anc_expanded = anchor_points.unsqueeze(0).expand(batch_size, -1, -1)
                target_ltrb = bbox2dist(
                    anc_expanded[fg_mask],
                    target_bboxes_grid[fg_mask],
                    self.reg_max,
                )
                dfl_val = self.dfl_loss(
                    pred_distri[fg_mask].view(-1, self.reg_max),
                    target_ltrb,
                ).view(-1, 1)
                loss_dfl = (dfl_val * weight).sum() / target_scores_sum
            else:
                loss_dfl = pred_distri.sum() * 0.0
        else:
            loss_box = pred_distri.sum() * 0.0
            loss_dfl = pred_distri.sum() * 0.0

        total = (
            loss_box * self.box_gain
            + loss_cls * self.cls_gain
            + loss_dfl * self.dfl_gain
        )
        loss_items = {
            "box": loss_box.detach(),
            "cls": loss_cls.detach(),
            "dfl": loss_dfl.detach(),
            "total": total.detach(),
        }
        return total, loss_items
