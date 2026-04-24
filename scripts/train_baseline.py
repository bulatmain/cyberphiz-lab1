"""Обучение бейзлайн-модели YOLOv11 (ultralytics) на датасете FireSmoke (пункт 2)."""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

DEFAULT_DATA = Path("datasets/firesmoke/data.yaml")


def train(
    model_ckpt: str,
    data_yaml: Path,
    epochs: int,
    imgsz: int,
    batch: int,
    project: str,
    name: str,
    seed: int,
    device: str,
) -> Path:
    model = YOLO(model_ckpt)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=project,
        name=name,
        seed=seed,
        device=device,
        exist_ok=True,
        patience=3,
        plots=True,
    )
    save_dir = Path(results.save_dir)
    best = save_dir / "weights" / "best.pt"
    print(f"[ok] Бейзлайн обучен: {best}")
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv11 baseline on FireSmoke")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    name = args.name or f"baseline_{Path(args.model).stem}"
    train(
        model_ckpt=args.model,
        data_yaml=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=name,
        seed=args.seed,
        device=args.device,
    )


if __name__ == "__main__":
    main()
