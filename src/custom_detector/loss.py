"""Loss-функции для SSD-like детектора: Focal + GIoU, плюс матчинг anchor↔GT (пункт 4)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .model import cxcywh_to_xyxy


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(0)
    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = area1[:, None] + area2[None, :] - inter + 1e-9
    return inter / union


def giou_loss(pred_xyxy: torch.Tensor, tgt_xyxy: torch.Tensor) -> torch.Tensor:
    area_p = (pred_xyxy[:, 2] - pred_xyxy[:, 0]).clamp(0) * (pred_xyxy[:, 3] - pred_xyxy[:, 1]).clamp(0)
    area_t = (tgt_xyxy[:, 2] - tgt_xyxy[:, 0]).clamp(0) * (tgt_xyxy[:, 3] - tgt_xyxy[:, 1]).clamp(0)
    lt = torch.max(pred_xyxy[:, :2], tgt_xyxy[:, :2])
    rb = torch.min(pred_xyxy[:, 2:], tgt_xyxy[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]
    union = area_p + area_t - inter + 1e-9
    iou = inter / union

    enc_lt = torch.min(pred_xyxy[:, :2], tgt_xyxy[:, :2])
    enc_rb = torch.max(pred_xyxy[:, 2:], tgt_xyxy[:, 2:])
    enc_wh = (enc_rb - enc_lt).clamp(min=0)
    enc_area = enc_wh[:, 0] * enc_wh[:, 1] + 1e-9
    giou = iou - (enc_area - union) / enc_area
    return (1 - giou).mean() if giou.numel() > 0 else torch.tensor(0.0, device=giou.device)


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        alpha_t = torch.where(targets == 0, 1 - self.alpha, torch.tensor(self.alpha, device=logits.device))
        loss = alpha_t * (1 - pt) ** self.gamma * ce
        return loss.sum()


def encode_boxes(matched_gt: torch.Tensor, anchors_cxcywh: torch.Tensor) -> torch.Tensor:
    tx = (matched_gt[:, 0] - anchors_cxcywh[:, 0]) / (anchors_cxcywh[:, 2] * 0.1 + 1e-9)
    ty = (matched_gt[:, 1] - anchors_cxcywh[:, 1]) / (anchors_cxcywh[:, 3] * 0.1 + 1e-9)
    tw = torch.log(matched_gt[:, 2] / (anchors_cxcywh[:, 2] + 1e-9)) / 0.2
    th = torch.log(matched_gt[:, 3] / (anchors_cxcywh[:, 3] + 1e-9)) / 0.2
    return torch.stack([tx, ty, tw, th], dim=-1)


def match_anchors_to_gt(
    anchors_cxcywh: torch.Tensor,
    gt_boxes_xyxy: torch.Tensor,
    gt_labels: torch.Tensor,
    iou_pos: float = 0.5,
    iou_neg: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = anchors_cxcywh.shape[0]
    if gt_boxes_xyxy.numel() == 0:
        return torch.zeros(n, dtype=torch.long, device=anchors_cxcywh.device), torch.full(
            (n,), -1, dtype=torch.long, device=anchors_cxcywh.device
        )
    anchors_xyxy = cxcywh_to_xyxy(anchors_cxcywh)
    iou = box_iou(anchors_xyxy, gt_boxes_xyxy)
    best_iou, best_idx = iou.max(dim=1)

    matched_labels = torch.zeros(n, dtype=torch.long, device=anchors_cxcywh.device)
    matched_labels[best_iou >= iou_pos] = gt_labels[best_idx[best_iou >= iou_pos]] + 1
    matched_labels[(best_iou >= iou_neg) & (best_iou < iou_pos)] = -1

    matched_gt_idx = torch.full((n,), -1, dtype=torch.long, device=anchors_cxcywh.device)
    matched_gt_idx[best_iou >= iou_pos] = best_idx[best_iou >= iou_pos]
    forced = iou.argmax(dim=0)
    for gt_i, a_i in enumerate(forced.tolist()):
        matched_labels[a_i] = gt_labels[gt_i] + 1
        matched_gt_idx[a_i] = gt_i
    return matched_labels, matched_gt_idx


class DetectionLoss(nn.Module):
    def __init__(self, bbox_weight: float = 2.0) -> None:
        super().__init__()
        self.focal = FocalLoss()
        self.bbox_weight = bbox_weight

    def forward(
        self,
        cls_logits: torch.Tensor,
        reg_deltas: torch.Tensor,
        decoded_boxes_cxcywh: torch.Tensor,
        anchors_cxcywh: torch.Tensor,
        targets: list[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        cls_total = torch.tensor(0.0, device=cls_logits.device)
        box_total = torch.tensor(0.0, device=cls_logits.device)
        num_pos_total = 0

        for b in range(cls_logits.shape[0]):
            tgt_boxes = targets[b]["boxes"].to(cls_logits.device)
            tgt_labels = targets[b]["labels"].to(cls_logits.device)
            matched_labels, matched_gt_idx = match_anchors_to_gt(
                anchors_cxcywh, tgt_boxes, tgt_labels
            )

            valid = matched_labels >= 0
            cls_loss = self.focal(cls_logits[b][valid], matched_labels[valid])
            cls_total = cls_total + cls_loss

            pos = matched_labels > 0
            num_pos = pos.sum().item()
            if num_pos > 0:
                pred_boxes = cxcywh_to_xyxy(decoded_boxes_cxcywh[b][pos])
                tgt_pos = tgt_boxes[matched_gt_idx[pos]]
                box_total = box_total + giou_loss(pred_boxes, tgt_pos) * num_pos
                num_pos_total += num_pos

        denom = max(num_pos_total, 1)
        return {
            "cls": cls_total / denom,
            "bbox": box_total / denom * self.bbox_weight,
            "total": (cls_total + box_total * self.bbox_weight) / denom,
        }
