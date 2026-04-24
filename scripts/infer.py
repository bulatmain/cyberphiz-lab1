"""Инференс обученной YOLO-модели на произвольных изображениях."""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def run_inference(
    weights: Path,
    source: Path,
    imgsz: int,
    conf: float,
    device: str,
    save_json: bool,
) -> Path:
    model = YOLO(str(weights))
    results = model.predict(
        source=str(source),
        imgsz=imgsz,
        conf=conf,
        device=device,
        save=True,
        save_txt=True,
        save_conf=True,
        save_json=save_json,
        verbose=False,
    )
    save_dir = Path(results[0].save_dir)
    print(f"[ok] Сохранено в {save_dir}")
    return save_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO inference on FireSmoke images")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--save-json", action="store_true")
    args = parser.parse_args()
    run_inference(
        weights=args.weights,
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save_json=args.save_json,
    )


if __name__ == "__main__":
    main()
