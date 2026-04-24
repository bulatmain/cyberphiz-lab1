"""PyTorch Dataset для YOLO-txt лейблов FireSmoke (пункт 4)."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


Split = Literal["train", "val", "test"]


class FireSmokeDataset(Dataset):
    def __init__(
        self,
        root: Path,
        split: Split = "train",
        image_size: int = 640,
        augment: bool = False,
    ) -> None:
        self.images_dir = root / "images" / split
        self.labels_dir = root / "labels" / split
        self.image_size = image_size
        self.augment = augment
        self.items: list[tuple[Path, Path]] = []
        for img_path in sorted(self.images_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            lbl_path = self.labels_dir / (img_path.stem + ".txt")
            if lbl_path.exists():
                self.items.append((img_path, lbl_path))
        if not self.items:
            raise FileNotFoundError(f"В {self.images_dir} не найдено пар image/label")

    def __len__(self) -> int:
        return len(self.items)

    def _load_labels(self, lbl_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
        boxes: list[list[float]] = []
        classes: list[int] = []
        for line in lbl_path.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            c, cx, cy, w, h = (float(x) for x in parts[:5])
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            boxes.append([x1, y1, x2, y2])
            classes.append(int(c))
        if not boxes:
            return torch.zeros((0, 4)), torch.zeros((0,), dtype=torch.long)
        return torch.tensor(boxes, dtype=torch.float32), torch.tensor(classes, dtype=torch.long)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        img_path, lbl_path = self.items[idx]
        img = Image.open(img_path).convert("RGB")
        boxes, classes = self._load_labels(lbl_path)

        img_tensor = TF.to_tensor(img)
        _, h, w = img_tensor.shape
        scale = self.image_size / max(h, w)
        new_h, new_w = int(round(h * scale)), int(round(w * scale))
        img_tensor = F.interpolate(img_tensor.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False)[0]
        pad_h = self.image_size - new_h
        pad_w = self.image_size - new_w
        img_tensor = F.pad(img_tensor, (0, pad_w, 0, pad_h), value=0.447)
        if boxes.numel() > 0:
            boxes = boxes.clone()
            boxes[:, [0, 2]] = boxes[:, [0, 2]] * new_w / self.image_size
            boxes[:, [1, 3]] = boxes[:, [1, 3]] * new_h / self.image_size

        if self.augment:
            if random.random() < 0.5:
                img_tensor = TF.hflip(img_tensor)
                if boxes.numel() > 0:
                    boxes = boxes.clone()
                    boxes[:, [0, 2]] = 1.0 - boxes[:, [2, 0]]
            img_tensor = TF.adjust_brightness(img_tensor, 1.0 + (random.random() - 0.5) * 0.4)
            img_tensor = TF.adjust_contrast(img_tensor, 1.0 + (random.random() - 0.5) * 0.4)

        img_tensor = TF.normalize(img_tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        return img_tensor, {"boxes": boxes, "labels": classes}


def collate_detection(
    batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]],
) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
    images = torch.stack([x[0] for x in batch], dim=0)
    targets = [x[1] for x in batch]
    return images, targets
