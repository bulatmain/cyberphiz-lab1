"""Скачивание датасета FireSmoke Detection YOLOv9 с Kaggle (нужен ~/.kaggle/kaggle.json)."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import zipfile
from pathlib import Path

DATASET_SLUG = "roscoekerby/firesmoke-detection-yolo-v9"
DEFAULT_RAW_DIR = Path("datasets/firesmoke_raw")


def ensure_kaggle_credentials() -> None:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        sys.stderr.write(
            "[ошибка] Не найден ~/.kaggle/kaggle.json.\n"
            "Создай его на https://www.kaggle.com/settings → Create New API Token,\n"
            "положи в ~/.kaggle/kaggle.json и выполни: chmod 600 ~/.kaggle/kaggle.json\n"
        )
        sys.exit(1)
    if (kaggle_json.stat().st_mode & 0o077) != 0:
        os.chmod(kaggle_json, 0o600)


def download_dataset(target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    marker = target_dir / ".downloaded"
    if marker.exists():
        print(f"[info] Датасет уже скачан в {target_dir}, пропускаю.")
        return target_dir

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as e:
        raise RuntimeError(
            "Пакет `kaggle` не установлен. Поставь: pip install kaggle"
        ) from e

    print(f"[info] Скачиваю {DATASET_SLUG} в {target_dir} ...")
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(DATASET_SLUG, path=str(target_dir), unzip=False, force=True)

    zip_files = list(target_dir.glob("*.zip"))
    if not zip_files:
        raise RuntimeError("Архив .zip после скачивания не найден")
    archive = zip_files[0]
    print(f"[info] Распаковываю {archive.name} ...")
    with zipfile.ZipFile(archive, "r") as zf:
        zf.extractall(target_dir)
    archive.unlink()

    marker.touch()
    print(f"[ok] Готово: {target_dir}")
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download FireSmoke dataset from Kaggle")
    parser.add_argument("--target", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.force and args.target.exists():
        shutil.rmtree(args.target)

    ensure_kaggle_credentials()
    download_dataset(args.target)


if __name__ == "__main__":
    main()
