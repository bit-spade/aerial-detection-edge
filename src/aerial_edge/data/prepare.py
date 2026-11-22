"""VisDrone dataset downloading, structure preparation, and statistics computation.

Why this script exists:
Prepares VisDrone2019-DET train and val sets following Ultralytics conventions,
converts raw annotations into clean normalized YOLO coordinates, tracks the data
via DVC without committing images to Git, and generates comprehensive statistics
(split counts, class distribution, tiny object ratios) saved to results/dataset_stats.csv.
"""

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from PIL import Image
from tqdm import tqdm
from ultralytics.utils.downloads import download

from aerial_edge.data.converter import VISDRONE_CLASSES, convert_visdrone_file

ASSETS_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0"


def download_visdrone(dataset_dir: Path, splits: list[str]) -> None:
    """Download VisDrone zip archives from Ultralytics assets release if not already extracted."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    urls = []
    for split in splits:
        archive_name = f"VisDrone2019-DET-{split}"
        # Check if already extracted or downloaded
        if (dataset_dir / archive_name).exists() or (dataset_dir / "images" / split).exists():
            continue
        urls.append(f"{ASSETS_URL}/{archive_name}.zip")

    if urls:
        print(f"Downloading {len(urls)} VisDrone archives to {dataset_dir}...")
        download(urls, dir=dataset_dir, threads=2)


def prepare_yolo_structure(raw_dir: Path, processed_dir: Path, splits: list[str]) -> None:
    """Organize raw images and convert labels into images/{split} and labels/{split}."""
    for split in splits:
        raw_split_dir = raw_dir / f"VisDrone2019-DET-{split}"
        img_out_dir = processed_dir / "images" / split
        lbl_out_dir = processed_dir / "labels" / split

        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        raw_img_dir = raw_split_dir / "images"
        raw_ann_dir = raw_split_dir / "annotations"

        if not raw_img_dir.exists():
            # If archive was extracted directly to processed_dir
            if (processed_dir / f"VisDrone2019-DET-{split}" / "images").exists():
                raw_split_dir = processed_dir / f"VisDrone2019-DET-{split}"
                raw_img_dir = raw_split_dir / "images"
                raw_ann_dir = raw_split_dir / "annotations"
            else:
                print(f"Directory {raw_img_dir} not found. Skipping preparation for {split}.")
                continue

        image_files = sorted(raw_img_dir.glob("*.jpg"))
        print(f"Processing {split} split ({len(image_files)} images)...")

        for img_path in tqdm(image_files, desc=f"Converting {split}"):
            dest_img = img_out_dir / img_path.name
            if not dest_img.exists():
                # Symlink or hardlink/copy to save disk space
                try:
                    dest_img.symlink_to(img_path.resolve())
                except OSError:
                    dest_img.write_bytes(img_path.read_bytes())

            ann_path = raw_ann_dir / f"{img_path.stem}.txt"
            lbl_path = lbl_out_dir / f"{img_path.stem}.txt"
            convert_visdrone_file(ann_path, dest_img, lbl_path)


def compute_dataset_stats(processed_dir: Path, splits: list[str]) -> pd.DataFrame:
    """Compute image counts, class counts, and object size distributions.

    In drone imagery, tiny objects (area < 32x32 = 1024 pixels in COCO metric)
    dominate the dataset. We compute both pixel area and normalized area.
    """
    records: list[dict[str, Any]] = []

    for split in splits:
        img_dir = processed_dir / "images" / split
        lbl_dir = processed_dir / "labels" / split

        if not img_dir.exists() or not lbl_dir.exists():
            continue

        image_files = sorted(img_dir.glob("*.jpg"))
        split_img_count = len(image_files)

        class_counts = dict.fromkeys(VISDRONE_CLASSES, 0)
        total_objects = 0
        tiny_objects = 0  # < 32x32 pixels = 1024 sq pixels
        small_objects = 0  # 32x32 to 96x96 pixels (1024 - 9216)
        medium_large_objects = 0  # > 96x96 pixels (> 9216)

        for img_file in tqdm(image_files, desc=f"Analyzing stats for {split}"):
            lbl_file = lbl_dir / f"{img_file.stem}.txt"
            if not lbl_file.exists():
                continue

            with Image.open(img_file) as img:
                w_px, h_px = img.size

            lines = lbl_file.read_text(encoding="utf-8").strip().splitlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(parts[0])
                w_norm = float(parts[3])
                h_norm = float(parts[4])

                box_w_px = w_norm * w_px
                box_h_px = h_norm * h_px
                area_px = box_w_px * box_h_px

                if 0 <= cls_id < len(VISDRONE_CLASSES):
                    class_counts[VISDRONE_CLASSES[cls_id]] += 1
                total_objects += 1

                if area_px < 1024:
                    tiny_objects += 1
                elif area_px < 9216:
                    small_objects += 1
                else:
                    medium_large_objects += 1

        tiny_pct = (tiny_objects / total_objects * 100) if total_objects > 0 else 0.0
        small_pct = (small_objects / total_objects * 100) if total_objects > 0 else 0.0
        med_large_pct = (medium_large_objects / total_objects * 100) if total_objects > 0 else 0.0

        for cls_name, count in class_counts.items():
            records.append(
                {
                    "split": split,
                    "total_images": split_img_count,
                    "total_objects": total_objects,
                    "class_name": cls_name,
                    "class_count": count,
                    "tiny_objects_count (<32px)": tiny_objects,
                    "tiny_pct": round(tiny_pct, 2),
                    "small_pct (32-96px)": round(small_pct, 2),
                    "medium_large_pct (>96px)": round(med_large_pct, 2),
                }
            )

    df = pd.DataFrame(records)
    return df


def main() -> None:
    """CLI entrypoint for dataset download, conversion, and statistics."""
    parser = argparse.ArgumentParser(description="Prepare VisDrone dataset and compute statistics.")
    parser.add_argument(
        "--config", type=str, default="configs/data.yaml", help="Path to data config."
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading if raw data is already present.",
    )
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    raw_dir = Path(config["dataset"]["raw_dir"])
    processed_dir = Path(config["dataset"]["processed_dir"])
    splits = ["train", "val"]

    if not args.skip_download:
        download_visdrone(raw_dir, splits)

    prepare_yolo_structure(raw_dir, processed_dir, splits)

    print("Computing dataset statistics...")
    stats_df = compute_dataset_stats(processed_dir, splits)

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "dataset_stats.csv"
    stats_df.to_csv(csv_path, index=False)
    print(f"Dataset stats saved to {csv_path}")


if __name__ == "__main__":
    main()
