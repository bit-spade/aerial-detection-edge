"""VisDrone dataset YAML generator for Ultralytics YOLO training.

Why this module exists:
Ultralytics requires a dataset definition YAML specifying path, train split
(either a folder or a text file of image paths), val split, and class names.
Generating this dynamically from config enables seamless switching between
the full training set and the curated/deduped training set.
"""

from pathlib import Path

import yaml

from aerial_edge.data.converter import VISDRONE_CLASSES


def generate_dataset_yaml(
    output_yaml_path: Path,
    dataset_root: Path,
    train_spec: str | Path,
    val_spec: str | Path = "images/val",
) -> Path:
    """Generate a YOLO dataset yaml pointing to either split directory or image list.

    Args:
        output_yaml_path: Where to save the generated yaml file.
        dataset_root: Root path of the VisDrone dataset (or repo root if using absolute list).
        train_spec: Relative folder (e.g. 'images/train') OR path to a text file listing images.
        val_spec: Relative folder or path to val images.

    Returns:
        Path to the generated yaml file.
    """
    output_yaml_path.parent.mkdir(parents=True, exist_ok=True)

    data_dict = {
        "path": str(dataset_root.resolve()),
        "train": str(train_spec),
        "val": str(val_spec),
        "names": dict(enumerate(VISDRONE_CLASSES)),
    }

    with open(output_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_dict, f, sort_keys=False)

    return output_yaml_path
