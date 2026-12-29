"""Task-Aligned Assigner (TAL) and IoU/CIoU helpers for B2-Net."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def bbox_iou(
    box1: torch.Tensor,
    box2: torch.Tensor,
    xywh: bool = False,
    CIoU: bool = False,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute element-wise (broadcastable) IoU or CIoU between boxes along dim -1."""
    if xywh:
        x1_c, y1_c, w1, h1 = box1.chunk(4, dim=-1)
        x2_c, y2_c, w2, h2 = box2.chunk(4, dim=-1)
        w1_h, h1_h = w1 * 0.5, h1 * 0.5
        w2_h, h2_h = w2 * 0.5, h2 * 0.5
        b1_x1, b1_y1, b1_x2, b1_y2 = x1_c - w1_h, y1_c - h1_h, x1_c + w1_h, y1_c + h1_h
        b2_x1, b2_y1, b2_x2, b2_y2 = x2_c - w2_h, y2_c - h2_h, x2_c + w2_h, y2_c + h2_h
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, dim=-1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, dim=-1)
        w1 = (b1_x2 - b1_x1).clamp(min=0.0)
        h1 = (b1_y2 - b1_y1).clamp(min=0.0)
        w2 = (b2_x2 - b2_x1).clamp(min=0.0)
        h2 = (b2_y2 - b2_y1).clamp(min=0.0)

    inter_x = (torch.minimum(b1_x2, b2_x2) - torch.maximum(b1_x1, b2_x1)).clamp(min=0.0)
    inter_y = (torch.minimum(b1_y2, b2_y2) - torch.maximum(b1_y1, b2_y1)).clamp(min=0.0)
    inter = inter_x * inter_y

    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    if not CIoU:
        return iou

    cw = torch.maximum(b1_x2, b2_x2) - torch.minimum(b1_x1, b2_x1)
    ch = torch.maximum(b1_y2, b2_y2) - torch.minimum(b1_y1, b2_y1)
    c2 = cw.pow(2) + ch.pow(2) + eps
    rho2 = (
        ((b2_x1 + b2_x2) - (b1_x1 + b1_x2)).pow(2)
        + ((b2_y1 + b2_y2) - (b1_y1 + b1_y2)).pow(2)
    ) * 0.25

    v = (4.0 / (math.pi**2)) * (
        torch.atan(w2 / (h2 + eps)) - torch.atan(w1 / (h1 + eps))
    ).pow(2)
    with torch.no_grad():
        alpha = v / (v - iou + (1.0 + eps))

    return iou - (rho2 / c2 + v * alpha)


def select_candidates_in_gts(
    xy_centers: torch.Tensor,
    gt_bboxes: torch.Tensor,
    eps: float = 1e-9,
) -> torch.Tensor:
    """Return boolean mask (B, M, N) indicating anchor centers inside each GT box."""
    n_anchors = xy_centers.shape[0]
    bs, n_boxes, _ = gt_bboxes.shape
    lt, rb = gt_bboxes.view(-1, 1, 4).chunk(2, dim=2)  # (B*M, 1, 2)
    anc = xy_centers.unsqueeze(0)  # (1, N, 2)
    bbox_deltas = torch.cat((anc - lt, rb - anc), dim=2).view(bs, n_boxes, n_anchors, -1)
    return bbox_deltas.amin(dim=3) > eps


def _select_highest_overlaps(
    mask_pos: torch.Tensor,
    overlaps: torch.Tensor,
    n_max_boxes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve anchors assigned to multiple GTs by keeping the GT with highest IoU."""
    fg_mask = mask_pos.sum(dim=-2)  # (B, N)
    if fg_mask.max() > 1:
        mask_multi_gts = (fg_mask.unsqueeze(1) > 1).expand(-1, n_max_boxes, -1)
        max_overlaps_idx = overlaps.argmax(dim=1)  # (B, N)
        is_max_overlaps = torch.zeros(mask_pos.shape, dtype=mask_pos.dtype, device=mask_pos.device)
        is_max_overlaps.scatter_(1, max_overlaps_idx.unsqueeze(1), 1.0)
        mask_pos = torch.where(mask_multi_gts, is_max_overlaps, mask_pos).float()
        fg_mask = mask_pos.sum(dim=-2)
    target_gt_idx = mask_pos.argmax(dim=-2)  # (B, N)
    return target_gt_idx, fg_mask, mask_pos


class TaskAlignedAssigner(nn.Module):
    """Dynamic Task-Aligned Assigner supporting empty (negative-only) batches."""

    def __init__(
        self,
        topk: int = 10,
        num_classes: int = 80,
        alpha: float = 0.5,
        beta: float = 6.0,
        eps: float = 1e-9,
    ) -> None:
        super().__init__()
        self.topk = int(topk)
        self.num_classes = int(num_classes)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.eps = float(eps)

    @torch.no_grad()
    def forward(
        self,
        pd_scores: torch.Tensor,
        pd_bboxes: torch.Tensor,
        anc_points: torch.Tensor,
        gt_labels: torch.Tensor,
        gt_bboxes: torch.Tensor,
        mask_gt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assign ground truths to anchors safely, including zero-GT negative batches."""
        bs, num_anchors, _ = pd_scores.shape
        device = pd_scores.device
        n_max_boxes = gt_bboxes.shape[1]

        if n_max_boxes == 0 or mask_gt.sum().item() == 0:
            return (
                torch.full((bs, num_anchors), self.num_classes, dtype=torch.long, device=device),
                torch.zeros((bs, num_anchors, 4), dtype=pd_bboxes.dtype, device=device),
                torch.zeros((bs, num_anchors, self.num_classes), dtype=pd_scores.dtype, device=device),
                torch.zeros((bs, num_anchors), dtype=torch.bool, device=device),
                torch.zeros((bs, num_anchors), dtype=torch.long, device=device),
            )

        mask_gt_bool = mask_gt.bool()  # (B, M, 1)
        mask_in_gts = select_candidates_in_gts(anc_points, gt_bboxes, eps=self.eps)  # (B, M, N)

        overlaps = bbox_iou(
            gt_bboxes.unsqueeze(2),
            pd_bboxes.unsqueeze(1),
            xywh=False,
            CIoU=True,
        ).squeeze(-1).clamp(min=0.0)  # (B, M, N)

        safe_labels = gt_labels.squeeze(-1).long().clamp(0, self.num_classes - 1)  # (B, M)
        batch_ind = torch.arange(bs, device=device).view(bs, 1).expand(-1, n_max_boxes)
        # (B, M, N)
        bbox_scores = pd_scores[batch_ind, :, safe_labels]

        mask_valid = (mask_in_gts & mask_gt_bool).to(pd_scores.dtype)
        align_metric = bbox_scores.clamp(min=0.0).pow(self.alpha) * overlaps.pow(self.beta) * mask_valid

        topk_k = min(self.topk, num_anchors)
        topk_metrics, topk_idxs = torch.topk(align_metric, topk_k, dim=-1, largest=True)
        topk_mask = (topk_metrics.max(dim=-1, keepdim=True).values > self.eps).expand_as(topk_idxs)
        topk_idxs = torch.where(topk_mask, topk_idxs, torch.zeros_like(topk_idxs))

        mask_topk = torch.zeros_like(align_metric)
        count_tensor = torch.zeros_like(align_metric)
        ones = torch.ones((bs, n_max_boxes, 1), dtype=align_metric.dtype, device=device)
        for k in range(topk_k):
            count_tensor.scatter_add_(-1, topk_idxs[:, :, k : k + 1], ones)
        mask_topk = (count_tensor > 0).to(align_metric.dtype)
        mask_topk = mask_topk * (count_tensor == 1).to(align_metric.dtype) + (
            (count_tensor > 1).to(align_metric.dtype) * (topk_metrics.min(dim=-1, keepdim=True).values >= 0).to(align_metric.dtype)
        )
        mask_pos = mask_topk * mask_valid

        target_gt_idx, fg_mask_f, mask_pos = _select_highest_overlaps(mask_pos, overlaps, n_max_boxes)
        fg_mask = fg_mask_f > 0

        batch_idx_flat = torch.arange(bs, device=device).unsqueeze(1) * n_max_boxes
        target_gt_flat = (target_gt_idx + batch_idx_flat).view(-1)

        target_labels = safe_labels.view(-1)[target_gt_flat].view(bs, num_anchors)
        target_labels = torch.where(fg_mask, target_labels, torch.full_like(target_labels, self.num_classes))

        target_bboxes = gt_bboxes.view(-1, 4)[target_gt_flat].view(bs, num_anchors, 4)

        target_scores = torch.zeros((bs, num_anchors, self.num_classes), dtype=pd_scores.dtype, device=device)
        valid_cls_labels = target_labels.clamp(0, self.num_classes - 1)
        target_scores.scatter_(2, valid_cls_labels.unsqueeze(-1), 1.0)
        target_scores = target_scores * fg_mask.unsqueeze(-1).to(pd_scores.dtype)

        align_metric_pos = align_metric * mask_pos
        pos_overlaps = overlaps * mask_pos
        max_pos_overlaps = pos_overlaps.amax(dim=-1, keepdim=True)
        max_pos_metrics = align_metric_pos.amax(dim=-1, keepdim=True)
        norm_align_metric = (
            (align_metric_pos * max_pos_overlaps) / (max_pos_metrics + self.eps)
        ).amax(dim=-2).unsqueeze(-1)
        target_scores = target_scores * norm_align_metric.clamp(0.0, 1.0)

        return target_labels, target_bboxes, target_scores, fg_mask, target_gt_idx


__all__ = ["bbox_iou", "select_candidates_in_gts", "TaskAlignedAssigner"]
