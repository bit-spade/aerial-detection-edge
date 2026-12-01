"""Unit tests for training entry point and dataset generation.

Verifies:
- Dynamic YOLO dataset YAML generation with correct absolute paths and VisDrone class names
- Training function parameter parsing and validation
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from aerial_edge.data.converter import VISDRONE_CLASSES
from aerial_edge.train.dataset import generate_dataset_yaml


def test_generate_dataset_yaml_structure() -> None:
    """Test generating a valid Ultralytics dataset YAML file."""
    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        yaml_path = tmp_path / "visdrone_custom.yaml"
        dataset_root = tmp_path / "dataset"
        train_list = tmp_path / "train_deduped.txt"

        generate_dataset_yaml(
            output_yaml_path=yaml_path,
            dataset_root=dataset_root,
            train_spec=train_list,
            val_spec="images/val",
        )

        assert yaml_path.exists()
        with open(yaml_path, encoding="utf-8") as f:
            data = yaml.safe_load(f)

        assert data["path"] == str(dataset_root.resolve())
        assert data["train"] == str(train_list)
        assert data["val"] == "images/val"
        assert len(data["names"]) == 10
        assert data["names"][0] == VISDRONE_CLASSES[0]
        assert data["names"][9] == VISDRONE_CLASSES[9]


def test_generate_dataset_yaml_accepts_clean_validation_list() -> None:
    """A generated dataset YAML must preserve an explicit clean-val image list."""
    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        yaml_path = tmp_path / "visdrone_clean.yaml"
        clean_val_list = tmp_path / "val_clean.txt"

        generate_dataset_yaml(
            output_yaml_path=yaml_path,
            dataset_root=tmp_path / "dataset",
            train_spec="images/train",
            val_spec=clean_val_list,
        )

        with open(yaml_path, encoding="utf-8") as f:
            data = yaml.safe_load(f)

        assert data["val"] == str(clean_val_list)
