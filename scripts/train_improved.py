"""Обучение улучшенного бейзлайна: проверка гипотез H1..H5 + финал (пункт 3)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from ultralytics import YOLO

DEFAULT_DATA = Path("datasets/firesmoke/data.yaml")

EXPERIMENTS: dict[str, dict[str, Any]] = {
    "aug_strong": {
        "mosaic": 1.0,
        "mixup": 0.1,
        "hsv_h": 0.02,
        "hsv_s": 0.7,
        "hsv_v": 0.5,
        "degrees": 10,
        "scale": 0.6,
    },
    "hires": {"imgsz": 960},
    "adamw": {"optimizer": "AdamW", "cos_lr": True, "lr0": 0.001},
    "freeze": {"freeze": 10},
    "balance": {"cls": 1.5},
    "final": {
        "mosaic": 1.0,
        "mixup": 0.1,
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.5,
        "optimizer": "AdamW",
        "cos_lr": True,
        "lr0": 0.001,
        "imgsz": 960,
    },
}


def run_experiment(
    experiment: str,
    model_ckpt: str,
    data_yaml: Path,
    base_epochs: int,
    base_imgsz: int,
    batch: int,
    project: str,
    seed: int,
    device: str,
) -> Path:
    if experiment not in EXPERIMENTS:
        raise KeyError(f"Неизвестный эксперимент: {experiment}. Доступно: {list(EXPERIMENTS)}")

    overrides: dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": base_epochs,
        "imgsz": base_imgsz,
        "batch": batch,
        "project": project,
        "name": f"improved_{experiment}",
        "seed": seed,
        "device": device,
        "exist_ok": True,
        "patience": 3,
        "plots": True,
    }
    overrides.update(EXPERIMENTS[experiment])
    model = YOLO(model_ckpt)
    results = model.train(**overrides)
    best = Path(results.save_dir) / "weights" / "best.pt"
    print(f"[ok] {experiment}: {best}")
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Train improved YOLOv11 on FireSmoke")
    parser.add_argument("--experiment", default="final", choices=list(EXPERIMENTS.keys()))
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    run_experiment(
        experiment=args.experiment,
        model_ckpt=args.model,
        data_yaml=args.data,
        base_epochs=args.epochs,
        base_imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        seed=args.seed,
        device=args.device,
    )


if __name__ == "__main__":
    main()
