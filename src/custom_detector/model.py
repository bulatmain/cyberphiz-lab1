"""Одношкальный SSD-like детектор на MobileNetV3-Small backbone (пункт 4)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


@dataclass
class DetectorConfig:
    num_classes: int = 2
    image_size: int = 640
    anchor_scales: tuple[float, ...] = (0.1, 0.2, 0.4)
    anchor_ratios: tuple[float, ...] = (0.5, 1.0, 2.0)
    stride: int = 32


def generate_anchors(
    image_size: int,
    feature_size: int,
    scales: tuple[float, ...],
    ratios: tuple[float, ...],
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    ys = (torch.arange(feature_size, device=device) + 0.5) / feature_size
    xs = (torch.arange(feature_size, device=device) + 0.5) / feature_size
    cy, cx = torch.meshgrid(ys, xs, indexing="ij")
    cxcy = torch.stack([cx, cy], dim=-1).reshape(-1, 2)

    whs: list[torch.Tensor] = []
    for s in scales:
        for r in ratios:
            w = s * (r**0.5)
            h = s / (r**0.5)
            whs.append(torch.tensor([w, h], device=device))
    wh = torch.stack(whs, dim=0)

    anchors = torch.cat(
        [cxcy.repeat_interleave(len(whs), dim=0), wh.repeat(cxcy.shape[0], 1)],
        dim=-1,
    )
    return anchors


class CustomDetector(nn.Module):
    def __init__(self, cfg: DetectorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        backbone = mobilenet_v3_small(weights=weights)
        self.backbone = backbone.features
        in_channels = 576
        self.num_anchors = len(cfg.anchor_scales) * len(cfg.anchor_ratios)
        mid = 128
        self.shared = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.cls_head = nn.Conv2d(mid, self.num_anchors * (cfg.num_classes + 1), kernel_size=3, padding=1)
        self.reg_head = nn.Conv2d(mid, self.num_anchors * 4, kernel_size=3, padding=1)
        nn.init.constant_(self.cls_head.bias, -2.0)
        nn.init.normal_(self.reg_head.weight, std=0.01)
        nn.init.constant_(self.reg_head.bias, 0.0)

        feat_size = cfg.image_size // cfg.stride
        anchors = generate_anchors(cfg.image_size, feat_size, cfg.anchor_scales, cfg.anchor_ratios)
        self.register_buffer("anchors", anchors)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(images)
        x = self.shared(feat)
        cls = self.cls_head(x)
        reg = self.reg_head(x)
        b = cls.shape[0]
        num_classes_plus_bg = self.cfg.num_classes + 1
        cls = cls.view(b, self.num_anchors, num_classes_plus_bg, cls.shape[-2], cls.shape[-1])
        cls = cls.permute(0, 3, 4, 1, 2).contiguous().view(b, -1, num_classes_plus_bg)
        reg = reg.view(b, self.num_anchors, 4, reg.shape[-2], reg.shape[-1])
        reg = reg.permute(0, 3, 4, 1, 2).contiguous().view(b, -1, 4)
        return cls, reg

    def decode(self, reg_deltas: torch.Tensor) -> torch.Tensor:
        anchors = self.anchors
        tx, ty, tw, th = reg_deltas.unbind(-1)
        cx = anchors[:, 0] + tx * anchors[:, 2] * 0.1
        cy = anchors[:, 1] + ty * anchors[:, 3] * 0.1
        w = anchors[:, 2] * torch.exp(tw * 0.2)
        h = anchors[:, 3] * torch.exp(th * 0.2)
        return torch.stack([cx, cy, w, h], dim=-1)


def cxcywh_to_xyxy(box: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = box.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)


def xyxy_to_cxcywh(box: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = box.unbind(-1)
    return torch.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dim=-1)
