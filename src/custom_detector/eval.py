"""Оценка собственного детектора через torchmetrics.detection (пункт 4)."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import nms

from .dataset import FireSmokeDataset, collate_detection
from .model import CustomDetector, DetectorConfig, cxcywh_to_xyxy


@torch.no_grad()
def predict(
    model: CustomDetector,
    images: torch.Tensor,
    score_thresh: float = 0.1,
    iou_thresh: float = 0.5,
    top_k: int = 100,
) -> list[dict[str, torch.Tensor]]:
    cls_logits, reg_deltas = model(images)
    scores_all = cls_logits.softmax(dim=-1)
    decoded_cxcywh = model.decode(reg_deltas)
    decoded_xyxy = cxcywh_to_xyxy(decoded_cxcywh)

    outputs: list[dict[str, torch.Tensor]] = []
    num_classes = scores_all.shape[-1] - 1
    for b in range(images.shape[0]):
        boxes_per_img: list[torch.Tensor] = []
        scores_per_img: list[torch.Tensor] = []
        labels_per_img: list[torch.Tensor] = []
        for c in range(1, num_classes + 1):
            cls_scores = scores_all[b, :, c]
            keep = cls_scores > score_thresh
            if keep.sum() == 0:
                continue
            b_boxes = decoded_xyxy[b][keep]
            b_scores = cls_scores[keep]
            nms_keep = nms(b_boxes, b_scores, iou_thresh)
            nms_keep = nms_keep[:top_k]
            boxes_per_img.append(b_boxes[nms_keep])
            scores_per_img.append(b_scores[nms_keep])
            labels_per_img.append(torch.full((nms_keep.numel(),), c - 1, dtype=torch.long, device=images.device))
        if boxes_per_img:
            outputs.append(
                {
                    "boxes": torch.cat(boxes_per_img, dim=0),
                    "scores": torch.cat(scores_per_img, dim=0),
                    "labels": torch.cat(labels_per_img, dim=0),
                }
            )
        else:
            outputs.append(
                {
                    "boxes": torch.zeros((0, 4), device=images.device),
                    "scores": torch.zeros((0,), device=images.device),
                    "labels": torch.zeros((0,), dtype=torch.long, device=images.device),
                }
            )
    return outputs


def evaluate(
    weights: Path,
    data_root: Path,
    split: str,
    imgsz: int,
    batch: int,
    num_workers: int,
    device: str,
) -> dict[str, float]:
    ckpt = torch.load(weights, map_location="cpu")
    cfg = DetectorConfig(**ckpt["cfg"])
    model = CustomDetector(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ds = FireSmokeDataset(data_root, split, imgsz, augment=False)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=num_workers, collate_fn=collate_detection)

    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    for images, targets in loader:
        images = images.to(device)
        preds = predict(model, images)
        formatted_targets = [
            {
                "boxes": t["boxes"].to(device),
                "labels": t["labels"].to(device),
            }
            for t in targets
        ]
        metric.update(preds, formatted_targets)
    res = metric.compute()
    return {k: float(v) for k, v in res.items() if torch.is_tensor(v) and v.numel() == 1}


def append_to_report(row_name: str, metrics: dict[str, float], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "# Собственная имплементация vs ultralytics YOLOv11",
        "",
        "| Эксперимент | mAP@0.5 | mAP@0.5:0.95 |",
        "|---|---:|---:|",
    ]
    map50 = metrics.get("map_50", 0.0)
    map_all = metrics.get("map", 0.0)
    row = f"| `{row_name}` | {map50:.4f} | {map_all:.4f} |"
    if not out_path.exists():
        out_path.write_text("\n".join(header + [row, ""]), encoding="utf-8")
    else:
        with out_path.open("a", encoding="utf-8") as f:
            f.write(row + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate custom detector")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("datasets/firesmoke"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--row-name", default="custom_none")
    parser.add_argument("--out", type=Path, default=Path("reports/custom_vs_yolo.md"))
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    metrics = evaluate(
        weights=args.weights,
        data_root=args.data_root,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        num_workers=args.num_workers,
        device=device,
    )
    print(f"[ok] metrics: {metrics}")
    append_to_report(args.row_name, metrics, args.out)
    print(f"[ok] Отчёт обновлён: {args.out}")


if __name__ == "__main__":
    main()
