"""Нормализация распакованного датасета FireSmoke в каноническую YOLO-раскладку."""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path
from typing import Iterable

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def find_image_label_pairs(root: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for img_path in root.rglob("*"):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        cand_txt = img_path.with_suffix(".txt")
        if cand_txt.exists():
            pairs.append((img_path, cand_txt))
            continue
        if "images" in img_path.parts:
            rel = img_path.relative_to(root)
            parts = list(rel.parts)
            try:
                idx = parts.index("images")
                parts[idx] = "labels"
                cand = root.joinpath(*parts).with_suffix(".txt")
                if cand.exists():
                    pairs.append((img_path, cand))
            except ValueError:
                pass
    return pairs


def detect_split(img_path: Path) -> str | None:
    for p in img_path.parts:
        lp = p.lower()
        if lp in {"train", "training"}:
            return "train"
        if lp in {"val", "valid", "validation"}:
            return "val"
        if lp == "test":
            return "test"
    return None


def split_random(
    pairs: list[tuple[Path, Path]],
    train: float = 0.8,
    val: float = 0.1,
    seed: int = 42,
) -> dict[str, list[tuple[Path, Path]]]:
    rng = random.Random(seed)
    shuffled = pairs[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * train)
    n_val = int(n * val)
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def copy_pairs(pairs: Iterable[tuple[Path, Path]], dst_root: Path, split: str) -> int:
    img_dir = dst_root / "images" / split
    lbl_dir = dst_root / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for img, lbl in pairs:
        dst_img = img_dir / img.name
        dst_lbl = lbl_dir / lbl.name
        if not dst_img.exists():
            shutil.copy2(img, dst_img)
        if not dst_lbl.exists():
            shutil.copy2(lbl, dst_lbl)
        count += 1
    return count


def write_data_yaml(dst_root: Path, class_names: list[str]) -> None:
    content = [
        f"path: {dst_root.resolve()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    for i, name in enumerate(class_names):
        content.append(f"  {i}: {name}")
    (dst_root / "data.yaml").write_text("\n".join(content) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare FireSmoke dataset in YOLO layout")
    parser.add_argument("--raw", type=Path, default=Path("datasets/firesmoke_raw"))
    parser.add_argument("--out", type=Path, default=Path("datasets/firesmoke"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--classes", nargs="+", default=["fire", "smoke"])
    args = parser.parse_args()

    if not args.raw.exists():
        raise FileNotFoundError(f"Сырой датасет не найден: {args.raw}. Запусти download_data.py.")

    print(f"[info] Сканирую {args.raw} ...")
    pairs = find_image_label_pairs(args.raw)
    if not pairs:
        raise RuntimeError("Не нашлось ни одной пары image/label. Проверь структуру датасета.")
    print(f"[info] Найдено {len(pairs)} пар image/label")

    by_split: dict[str, list[tuple[Path, Path]]] = {"train": [], "val": [], "test": []}
    for img, lbl in pairs:
        split = detect_split(img)
        if split is None:
            by_split.setdefault("__unknown__", []).append((img, lbl))
        else:
            by_split[split].append((img, lbl))

    if by_split.get("__unknown__") and not any(by_split[k] for k in ("train", "val", "test")):
        print("[info] Нет встроенной раскладки — делаю случайный split 80/10/10")
        by_split = split_random(by_split["__unknown__"], seed=args.seed)
    elif not by_split["val"] and by_split["train"]:
        print("[info] Нет val-сплита — отрежу 10% от train")
        rng = random.Random(args.seed)
        rng.shuffle(by_split["train"])
        cut = max(1, int(len(by_split["train"]) * 0.1))
        by_split["val"] = by_split["train"][:cut]
        by_split["train"] = by_split["train"][cut:]
    if not by_split["test"]:
        print("[info] Нет test-сплита — дублирую val в test")
        by_split["test"] = by_split["val"]

    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        n = copy_pairs(by_split[split], args.out, split)
        print(f"[info] {split}: скопировано {n} файлов")

    write_data_yaml(args.out, args.classes)
    print(f"[ok] Готово: {args.out}/data.yaml")


if __name__ == "__main__":
    main()
