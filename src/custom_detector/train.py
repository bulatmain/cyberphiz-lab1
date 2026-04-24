"""Обучение собственного SSD-like детектора на FireSmoke (пункт 4 задания)."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import FireSmokeDataset, collate_detection
from .loss import DetectionLoss
from .model import CustomDetector, DetectorConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: CustomDetector,
    loader: DataLoader,
    loss_fn: DetectionLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    totals = {"cls": 0.0, "bbox": 0.0, "total": 0.0}
    n = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        cls_logits, reg_deltas = model(images)
        decoded = model.decode(reg_deltas)
        losses = loss_fn(cls_logits, reg_deltas, decoded, model.anchors, targets)

        optimizer.zero_grad(set_to_none=True)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        for k in totals:
            totals[k] += losses[k].item()
        n += 1
    return {k: v / max(n, 1) for k, v in totals.items()}


@torch.no_grad()
def validate(
    model: CustomDetector,
    loader: DataLoader,
    loss_fn: DetectionLoss,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    totals = {"cls": 0.0, "bbox": 0.0, "total": 0.0}
    n = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        cls_logits, reg_deltas = model(images)
        decoded = model.decode(reg_deltas)
        losses = loss_fn(cls_logits, reg_deltas, decoded, model.anchors, targets)
        for k in totals:
            totals[k] += losses[k].item()
        n += 1
    return {k: v / max(n, 1) for k, v in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom SSD-like detector on FireSmoke")
    parser.add_argument("--data-root", type=Path, default=Path("datasets/firesmoke"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--aug", choices=["none", "strong"], default="none")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("runs/custom"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    run_dir = args.out / args.aug
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = DetectorConfig(num_classes=args.num_classes, image_size=args.imgsz)
    model = CustomDetector(cfg).to(device)
    loss_fn = DetectionLoss().to(device)

    augment = args.aug == "strong"
    train_ds = FireSmokeDataset(args.data_root, "train", args.imgsz, augment=augment)
    val_ds = FireSmokeDataset(args.data_root, "val", args.imgsz, augment=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_detection,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_detection,
        pin_memory=True,
    )

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_total = float("inf")
    log_path = run_dir / "train.log"
    log_lines: list[str] = []
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_metrics = validate(model, val_loader, loss_fn, device)
        scheduler.step()

        line = (
            f"epoch={epoch:03d} "
            f"lr={optimizer.param_groups[0]['lr']:.5f} "
            f"train_total={train_metrics['total']:.4f} "
            f"train_cls={train_metrics['cls']:.4f} "
            f"train_bbox={train_metrics['bbox']:.4f} "
            f"val_total={val_metrics['total']:.4f}"
        )
        print(line)
        log_lines.append(line)
        log_path.write_text("\n".join(log_lines) + "\n")

        if val_metrics["total"] < best_val_total:
            best_val_total = val_metrics["total"]
            torch.save(
                {"model": model.state_dict(), "cfg": cfg.__dict__, "epoch": epoch},
                run_dir / "best.pth",
            )

    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, run_dir / "last.pth")
    print(f"[ok] Готово. Веса: {run_dir / 'best.pth'}")


if __name__ == "__main__":
    main()
