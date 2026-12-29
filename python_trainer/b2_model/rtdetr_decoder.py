"""RT-DETR Decoder (IoU-aware query selection + pure opset-17 cross-attention) and loss."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F

from .rtdetr_encoder import MultiHeadSelfAttention

__all__ = [
    "MLP",
    "TransformerDecoderLayer",
    "RTDETRDecoder",
    "RTDETRSimpleLoss",
    "box_cxcywh_to_xyxy",
    "box_xyxy_to_cxcywh",
    "generalized_box_iou",
]


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert ``(cx, cy, w, h)`` boxes to ``(x1, y1, x2, y2)``."""
    cx, cy, w, h = boxes.unbind(-1)
    half_w = 0.5 * w
    half_h = 0.5 * h
    return torch.stack((cx - half_w, cy - half_h, cx + half_w, cy + half_h), dim=-1)


def box_xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """Convert ``(x1, y1, x2, y2)`` boxes to ``(cx, cy, w, h)``."""
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack(((x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1), dim=-1)


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Compute pairwise Generalized IoU between ``(N, 4)`` and ``(M, 4)`` xyxy boxes."""
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))

    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0.0) * (
        boxes1[:, 3] - boxes1[:, 1]
    ).clamp(min=0.0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0.0) * (
        boxes2[:, 3] - boxes2[:, 1]
    ).clamp(min=0.0)

    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, :, 0] * wh[:, :, 1]

    union = area1[:, None] + area2[None, :] - inter
    iou = inter / union.clamp(min=1e-6)

    enc_lt = torch.min(boxes1[:, None, :2], boxes2[None, :, :2])
    enc_rb = torch.max(boxes1[:, None, 2:], boxes2[None, :, 2:])
    enc_wh = (enc_rb - enc_lt).clamp(min=0.0)
    enc_area = enc_wh[:, :, 0] * enc_wh[:, :, 1]

    return iou - (enc_area - union) / enc_area.clamp(min=1e-6)


class MLP(nn.Module):
    """Multi-layer perceptron with ReLU activations."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        dims = [input_dim] + [hidden_dim] * (self.num_layers - 1) + [output_dim]
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(self.num_layers)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < self.num_layers - 1:
                x = F.relu(x)
        return x


class TransformerDecoderLayer(nn.Module):
    """Pure opset-17 Transformer decoder layer (self-attn + cross-attn + FFN)."""

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 512,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, num_heads=nhead)
        self.cross_attn = MultiHeadSelfAttention(d_model, num_heads=nhead)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.act = nn.GELU()
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(
        self,
        tgt: torch.Tensor,
        query_pos: torch.Tensor,
        memory: torch.Tensor,
        memory_pos: torch.Tensor,
    ) -> torch.Tensor:
        # Query self-attention
        q = k = tgt + query_pos
        tgt2 = self.self_attn(q, k, tgt)
        tgt = self.norm1(tgt + self.dropout(tgt2))

        # Encoder-decoder cross-attention (pure matmul + softmax)
        tgt2 = self.cross_attn(tgt + query_pos, memory + memory_pos, memory)
        tgt = self.norm2(tgt + self.dropout(tgt2))

        # Feed-forward network
        tgt2 = self.linear2(self.dropout(self.act(self.linear1(tgt))))
        return self.norm3(tgt + self.dropout(tgt2))


class RTDETRDecoder(nn.Module):
    """RT-DETR Decoder with IoU-aware top-K query selection and iterative refinement."""

    strides: torch.Tensor

    def __init__(
        self,
        num_classes: int,
        hidden_dim: int = 256,
        num_queries: int = 300,
        num_heads: int = 8,
        num_decoder_layers: int = 3,
        dim_feedforward: int = 512,
        strides: Sequence[int] = (8, 16, 32),
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes}.")
        if num_queries <= 0:
            raise ValueError(f"num_queries must be positive, got {num_queries}.")
        if num_decoder_layers <= 0:
            raise ValueError(
                f"num_decoder_layers must be positive, got {num_decoder_layers}."
            )

        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.num_queries = int(num_queries)
        self.num_decoder_layers = int(num_decoder_layers)
        self.num_levels = len(strides)
        self.register_buffer(
            "strides", torch.tensor(list(strides), dtype=torch.float32)
        )
        self.export_mode: bool = False

        # Encoder memory projection + IoU-aware query selection heads
        self.enc_output = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
        )
        self.enc_score_head = nn.Linear(self.hidden_dim, self.num_classes)
        self.enc_bbox_head = MLP(self.hidden_dim, self.hidden_dim, 4, num_layers=3)

        # Positional projections for decoder queries and encoder memory anchors
        self.query_pos_head = MLP(4, self.hidden_dim * 2, self.hidden_dim, num_layers=2)
        self.enc_pos_head = MLP(4, self.hidden_dim * 2, self.hidden_dim, num_layers=2)

        # Iterative transformer decoder layers + per-layer prediction heads
        self.decoder_layers = nn.ModuleList(
            TransformerDecoderLayer(
                d_model=self.hidden_dim,
                nhead=num_heads,
                dim_feedforward=dim_feedforward,
            )
            for _ in range(self.num_decoder_layers)
        )
        self.dec_score_head = nn.ModuleList(
            nn.Linear(self.hidden_dim, self.num_classes)
            for _ in range(self.num_decoder_layers)
        )
        self.dec_bbox_head = nn.ModuleList(
            MLP(self.hidden_dim, self.hidden_dim, 4, num_layers=3)
            for _ in range(self.num_decoder_layers)
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        bias_init = -math.log((1.0 - 0.01) / 0.01)
        nn.init.constant_(self.enc_score_head.bias, bias_init)
        nn.init.constant_(self.enc_bbox_head.layers[-1].weight, 0.0)
        nn.init.constant_(self.enc_bbox_head.layers[-1].bias, 0.0)
        for cls_head, box_head in zip(self.dec_score_head, self.dec_bbox_head):
            nn.init.constant_(cls_head.bias, bias_init)
            nn.init.constant_(box_head.layers[-1].weight, 0.0)
            nn.init.constant_(box_head.layers[-1].bias, 0.0)

    def set_export_mode(self, enabled: bool = True) -> "RTDETRDecoder":
        """Toggle ONNX export mode on the RT-DETR decoder."""
        self.export_mode = bool(enabled)
        return self

    def _build_memory_and_anchors(
        self,
        feats: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Flatten (S3, S4, S5) into memory ``(B, N, D)`` and logit-space anchors ``(1, N, 4)``."""
        memories: list[torch.Tensor] = []
        anchors_norm: list[torch.Tensor] = []

        for lvl, feat in enumerate(feats):
            bsz, _, h, w = feat.shape
            dtype = feat.dtype
            device = feat.device

            gx = (torch.arange(w, device=device, dtype=dtype) + 0.5) / float(w)
            gy = (torch.arange(h, device=device, dtype=dtype) + 0.5) / float(h)
            grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")

            base_wh = min(0.05 * (2.0**lvl), 0.90)
            bw = torch.full_like(grid_x, base_wh)
            bh = torch.full_like(grid_y, base_wh)

            lvl_anchor = torch.stack((grid_x, grid_y, bw, bh), dim=-1).reshape(-1, 4)
            anchors_norm.append(lvl_anchor)
            memories.append(feat.flatten(2).transpose(1, 2))

        memory = torch.cat(memories, dim=1)
        anc_norm = torch.cat(anchors_norm, dim=0).unsqueeze(0).clamp(0.01, 0.99)
        anc_logit = torch.log(anc_norm / (1.0 - anc_norm))
        return memory, anc_norm, anc_logit

    def forward(
        self,
        feats: Sequence[torch.Tensor],
    ) -> dict[str, Any] | torch.Tensor:
        """Run RT-DETR decoding.

        Training returns a dict with ``pred_logits``, ``pred_boxes``, ``enc_logits``,
        ``enc_boxes``, and ``aux_outputs`` (boxes in normalized ``cxcywh``).
        Eval/export returns ``(B, 4 + C, Q)`` in ``xywh_scores_transposed`` format
        (letterbox pixel coordinates + sigmoid class probabilities).
        """
        if len(feats) != self.num_levels:
            raise ValueError(
                f"Expected {self.num_levels} feature levels, got {len(feats)}."
            )

        memory, anc_norm, anc_logit = self._build_memory_and_anchors(feats)

        # IoU-aware top-K query selection
        enc_mem = self.enc_output(memory)
        enc_logits = self.enc_score_head(enc_mem)
        enc_boxes_logit = anc_logit + self.enc_bbox_head(enc_mem)
        enc_boxes = torch.sigmoid(enc_boxes_logit)

        max_scores = enc_logits.max(dim=-1).values  # (B, N_enc)
        # Deterministic tie-breaker + canonical index sort so PyTorch and ONNX Runtime
        # select identical TopK queries in identical order even on untrained/tied logits.
        tie_eps = (
            torch.arange(
                enc_mem.shape[1],
                0,
                -1,
                device=max_scores.device,
                dtype=max_scores.dtype,
            )
            * 1e-5
        ).unsqueeze(0)
        k = min(self.num_queries, int(enc_mem.shape[1]))
        _, topk_ind = torch.topk(max_scores + tie_eps, k, dim=1)
        topk_ind, _ = torch.sort(topk_ind, dim=1)

        idx_mem = topk_ind.unsqueeze(-1).expand(-1, -1, self.hidden_dim)
        idx_box = topk_ind.unsqueeze(-1).expand(-1, -1, 4)

        tgt = torch.gather(enc_mem, dim=1, index=idx_mem)
        ref_points_logit = torch.gather(enc_boxes_logit, dim=1, index=idx_box)
        if self.training and not self.export_mode:
            ref_points_logit = ref_points_logit.detach()

        mem_pos = self.enc_pos_head(anc_norm)  # (1, N_enc, D)

        all_logits: list[torch.Tensor] = []
        all_boxes: list[torch.Tensor] = []

        for layer_idx, dec_layer in enumerate(self.decoder_layers):
            ref_points = torch.sigmoid(ref_points_logit)
            query_pos = self.query_pos_head(ref_points)
            tgt = dec_layer(tgt, query_pos, enc_mem, mem_pos)

            delta_box = self.dec_bbox_head[layer_idx](tgt)
            refined_logit = ref_points_logit + delta_box
            pred_boxes = torch.sigmoid(refined_logit)
            pred_logits = self.dec_score_head[layer_idx](tgt)

            all_logits.append(pred_logits)
            all_boxes.append(pred_boxes)

            ref_points_logit = (
                refined_logit.detach()
                if (self.training and not self.export_mode)
                else refined_logit
            )

        if self.training and not self.export_mode:
            return {
                "pred_logits": all_logits[-1],
                "pred_boxes": all_boxes[-1],
                "enc_logits": enc_logits,
                "enc_boxes": enc_boxes,
                "aux_outputs": [
                    {"pred_logits": lg, "pred_boxes": bx}
                    for lg, bx in zip(all_logits[:-1], all_boxes[:-1])
                ],
            }

        # Eval / ONNX export: scale normalized cxcywh to letterbox pixel coordinates
        feat0 = feats[0]
        stride0 = self.strides[0].to(device=feat0.device, dtype=feat0.dtype)
        img_h = stride0 * float(feat0.shape[2])
        img_w = stride0 * float(feat0.shape[3])
        scale_wh = torch.stack((img_w, img_h, img_w, img_h)).view(1, 1, 4)

        boxes_px = all_boxes[-1] * scale_wh
        scores = torch.sigmoid(all_logits[-1])
        return torch.cat((boxes_px, scores), dim=-1).transpose(1, 2)


def _sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_boxes: float,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    ce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    loss = ce_loss * ((1.0 - p_t) ** gamma)
    if alpha >= 0.0:
        alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
        loss = alpha_t * loss
    return loss.sum() / max(num_boxes, 1.0)


class RTDETRSimpleLoss(nn.Module):
    """Hungarian-matched loss for RT-DETR training and verification."""

    def __init__(
        self,
        num_classes: int,
        cls_weight: float = 2.0,
        l1_weight: float = 5.0,
        giou_weight: float = 2.0,
        enc_weight: float = 1.0,
        aux_weight: float = 1.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.cls_weight = float(cls_weight)
        self.l1_weight = float(l1_weight)
        self.giou_weight = float(giou_weight)
        self.enc_weight = float(enc_weight)
        self.aux_weight = float(aux_weight)
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)

    @torch.no_grad()
    def _match_batch(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        gt_labels: torch.Tensor,
        gt_boxes: torch.Tensor,
        mask_gt: torch.Tensor | None,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        bsz = pred_logits.shape[0]
        device = pred_logits.device
        indices: list[tuple[torch.Tensor, torch.Tensor]] = []

        for b in range(bsz):
            if mask_gt is not None:
                valid = mask_gt[b].reshape(-1).bool()
                tgt_ids = gt_labels[b].reshape(-1)[valid].long()
                tgt_bbox = gt_boxes[b][valid]
            else:
                tgt_ids = gt_labels[b].reshape(-1).long()
                tgt_bbox = gt_boxes[b]

            if tgt_ids.numel() == 0:
                empty = torch.empty(0, dtype=torch.long, device=device)
                indices.append((empty, empty))
                continue

            out_prob = pred_logits[b].sigmoid()  # (Q, C)
            out_bbox = pred_boxes[b]  # (Q, 4)

            # Focal-style classification matching cost
            neg_cost = (
                (1.0 - self.focal_alpha)
                * (out_prob**self.focal_gamma)
                * (-(1.0 - out_prob + 1e-8).log())
            )
            pos_cost = (
                self.focal_alpha
                * ((1.0 - out_prob) ** self.focal_gamma)
                * (-(out_prob + 1e-8).log())
            )
            cost_cls = pos_cost[:, tgt_ids] - neg_cost[:, tgt_ids]

            cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)
            cost_giou = -generalized_box_iou(
                box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox)
            )

            cost = (
                self.cls_weight * cost_cls
                + self.l1_weight * cost_bbox
                + self.giou_weight * cost_giou
            )
            cost_np = np.nan_to_num(
                cost.detach().cpu().numpy(), nan=1e6, posinf=1e6, neginf=-1e6
            )
            row_ind, col_ind = linear_sum_assignment(cost_np)
            indices.append(
                (
                    torch.as_tensor(row_ind, dtype=torch.long, device=device),
                    torch.as_tensor(col_ind, dtype=torch.long, device=device),
                )
            )

        return indices

    def _compute_single_head_loss(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        gt_labels: torch.Tensor,
        gt_boxes: torch.Tensor,
        mask_gt: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        indices = self._match_batch(pred_logits, pred_boxes, gt_labels, gt_boxes, mask_gt)
        bsz, num_q, num_c = pred_logits.shape
        device = pred_logits.device

        target_classes = torch.zeros(
            (bsz, num_q, num_c), dtype=pred_logits.dtype, device=device
        )
        matched_preds: list[torch.Tensor] = []
        matched_tgts: list[torch.Tensor] = []
        total_boxes = 0

        for b, (src_idx, tgt_idx) in enumerate(indices):
            if src_idx.numel() == 0:
                continue
            if mask_gt is not None:
                valid = mask_gt[b].reshape(-1).bool()
                tgt_ids = gt_labels[b].reshape(-1)[valid].long()
                tgt_bbox = gt_boxes[b][valid]
            else:
                tgt_ids = gt_labels[b].reshape(-1).long()
                tgt_bbox = gt_boxes[b]

            target_classes[b, src_idx, tgt_ids[tgt_idx]] = 1.0
            matched_preds.append(pred_boxes[b, src_idx])
            matched_tgts.append(tgt_bbox[tgt_idx])
            total_boxes += int(src_idx.numel())

        num_boxes_norm = float(max(total_boxes, 1))
        loss_cls = _sigmoid_focal_loss(
            pred_logits,
            target_classes,
            num_boxes=num_boxes_norm,
            alpha=self.focal_alpha,
            gamma=self.focal_gamma,
        )

        if total_boxes > 0:
            src_boxes = torch.cat(matched_preds, dim=0)
            tgt_boxes = torch.cat(matched_tgts, dim=0)
            loss_l1 = F.l1_loss(src_boxes, tgt_boxes, reduction="sum") / num_boxes_norm
            giou_diag = torch.diag(
                generalized_box_iou(
                    box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(tgt_boxes)
                )
            )
            loss_giou = (1.0 - giou_diag).sum() / num_boxes_norm
        else:
            loss_l1 = pred_boxes.sum() * 0.0
            loss_giou = pred_boxes.sum() * 0.0

        return loss_cls, loss_l1, loss_giou

    def forward(
        self,
        outputs: dict[str, Any],
        gt_labels: torch.Tensor,
        gt_bboxes: torch.Tensor,
        mask_gt: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute total RT-DETR loss and component breakdown.

        Args:
            outputs: Training dict returned by ``RTDETRDecoder`` / ``B2RTDETRDetector``.
            gt_labels: Long tensor ``(B, M)`` or ``(B, M, 1)`` of class indices.
            gt_bboxes: Normalized ``cxcywh`` float tensor ``(B, M, 4)`` in ``[0, 1]``.
            mask_gt: Optional boolean validity mask ``(B, M)`` or ``(B, M, 1)``.
        """
        l_cls, l_l1, l_giou = self._compute_single_head_loss(
            outputs["pred_logits"],
            outputs["pred_boxes"],
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        total = (
            self.cls_weight * l_cls
            + self.l1_weight * l_l1
            + self.giou_weight * l_giou
        )

        if "enc_logits" in outputs and "enc_boxes" in outputs:
            e_cls, e_l1, e_giou = self._compute_single_head_loss(
                outputs["enc_logits"],
                outputs["enc_boxes"],
                gt_labels,
                gt_bboxes,
                mask_gt,
            )
            total = total + self.enc_weight * (
                self.cls_weight * e_cls
                + self.l1_weight * e_l1
                + self.giou_weight * e_giou
            )

        for aux in outputs.get("aux_outputs", []):
            a_cls, a_l1, a_giou = self._compute_single_head_loss(
                aux["pred_logits"],
                aux["pred_boxes"],
                gt_labels,
                gt_bboxes,
                mask_gt,
            )
            total = total + self.aux_weight * (
                self.cls_weight * a_cls
                + self.l1_weight * a_l1
                + self.giou_weight * a_giou
            )

        return total, {
            "cls": l_cls.detach(),
            "l1": l_l1.detach(),
            "giou": l_giou.detach(),
            "total": total.detach(),
        }
