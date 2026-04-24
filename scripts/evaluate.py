"""Сбор метрик по обученным YOLO-моделям и экспорт в markdown-отчёт."""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

DEFAULT_DATA = Path("datasets/firesmoke/data.yaml")


def f1_score(precision: float, recall: float) -> float:
    denom = precision + recall
    return 0.0 if denom == 0 else 2 * precision * recall / denom


def evaluate_run(weights_path: Path, data_yaml: Path, imgsz: int, device: str) -> dict[str, float]:
    model = YOLO(str(weights_path))
    metrics = model.val(data=str(data_yaml), imgsz=imgsz, device=device, plots=False, verbose=False)
    p = float(metrics.box.mp)
    r = float(metrics.box.mr)
    return {
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "precision": p,
        "recall": r,
        "F1": f1_score(p, r),
    }


def collect(runs_root: Path, prefix: str) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    if not runs_root.exists():
        return found
    for sub in sorted(runs_root.iterdir()):
        if not sub.is_dir() or not sub.name.startswith(prefix):
            continue
        best = sub / "weights" / "best.pt"
        if best.exists():
            found.append((sub.name, best))
    return found


def write_report(rows: list[tuple[str, dict[str, float]]], out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# {title}",
        "",
        "| Эксперимент | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, m in rows:
        lines.append(
            f"| `{name}` | {m['mAP50']:.4f} | {m['mAP50-95']:.4f} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['F1']:.4f} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ok] Отчёт записан: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained YOLO runs")
    parser.add_argument("--runs", type=Path, default=Path("runs/detect"))
    parser.add_argument("--prefix", default="baseline_")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", type=Path, default=Path("reports/baseline.md"))
    parser.add_argument("--title", default="Бейзлайн: сравнение YOLOv11 моделей")
    args = parser.parse_args()

    runs = collect(args.runs, args.prefix)
    if not runs:
        raise SystemExit(f"Не найдено обученных моделей c префиксом {args.prefix!r} в {args.runs}")

    rows: list[tuple[str, dict[str, float]]] = []
    for name, weights in runs:
        print(f"[info] Оцениваю {name} ...")
        rows.append((name, evaluate_run(weights, args.data, args.imgsz, args.device)))

    write_report(rows, args.out, args.title)


if __name__ == "__main__":
    main()
