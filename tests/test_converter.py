"""Unit tests for VisDrone to YOLO label conversion.

Verifies:
- Standard bounding box conversion to normalized center coordinates [0, 1]
- Category 1..10 mapped to 0..9
- Ignored regions (score=0, category=0, category=11) correctly filtered out
- Bounding boxes crossing image boundaries clipped safely
- Degenerate / negative / zero-sized boxes discarded
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from PIL import Image

from aerial_edge.data.converter import (
    convert_visdrone_bbox_to_yolo,
    convert_visdrone_file,
)


def test_standard_bbox_conversion() -> None:
    """Test standard conversion with clean coordinates."""
    # Image 1000 x 500
    # Box: left=100, top=50, width=200, height=100, score=1, category=1 (pedestrian)
    row = [100, 50, 200, 100, 1, 1, 0, 0]
    box = convert_visdrone_bbox_to_yolo(row, img_width=1000, img_height=500)

    assert box is not None
    assert box.class_id == 0  # 1 -> 0
    # x_center = (100 + 100) / 1000 = 0.2
    assert pytest.approx(box.x_center, 1e-5) == 0.2
    # y_center = (50 + 50) / 500 = 0.2
    assert pytest.approx(box.y_center, 1e-5) == 0.2
    # width = 200 / 1000 = 0.2
    assert pytest.approx(box.width, 1e-5) == 0.2
    # height = 100 / 500 = 0.2
    assert pytest.approx(box.height, 1e-5) == 0.2


def test_category_mapping_and_filtering() -> None:
    """Test category mapping (1..10 -> 0..9) and ignoring out-of-range categories."""
    # Score 0 (ignored evaluation region) -> skip
    assert convert_visdrone_bbox_to_yolo([10, 10, 50, 50, 0, 1, 0, 0], 100, 100) is None

    # Category 0 (ignored) -> skip
    assert convert_visdrone_bbox_to_yolo([10, 10, 50, 50, 1, 0, 0, 0], 100, 100) is None

    # Category 11 (others) -> skip
    assert convert_visdrone_bbox_to_yolo([10, 10, 50, 50, 1, 11, 0, 0], 100, 100) is None

    # Category 10 (motor) -> class_id 9
    box = convert_visdrone_bbox_to_yolo([10, 10, 50, 50, 1, 10, 0, 0], 100, 100)
    assert box is not None
    assert box.class_id == 9


def test_boundary_clipping() -> None:
    """Test that boxes extending outside image frame are clipped to [0, 1]."""
    # Box starts before 0 and extends past width
    # img: 100x100, left: -20, top: 10, w: 140, h: 40 -> clipped: [0, 10, 100, 40]
    row = [-20, 10, 140, 40, 1, 4, 0, 0]  # car -> class_id 3
    box = convert_visdrone_bbox_to_yolo(row, img_width=100, img_height=100)

    assert box is not None
    assert box.class_id == 3
    assert pytest.approx(box.x_center, 1e-5) == 0.5
    assert pytest.approx(box.width, 1e-5) == 1.0
    assert 0.0 <= box.y_center <= 1.0
    assert 0.0 <= box.height <= 1.0


def test_degenerate_boxes() -> None:
    """Zero or completely out-of-frame boxes should return None."""
    # Zero width
    assert convert_visdrone_bbox_to_yolo([10, 10, 0, 50, 1, 1, 0, 0], 100, 100) is None
    # Completely outside image boundary
    assert convert_visdrone_bbox_to_yolo([200, 200, 50, 50, 1, 1, 0, 0], 100, 100) is None


def test_convert_visdrone_file_end_to_end() -> None:
    """Test full file conversion with temporary image and label files."""
    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        img_path = tmp_path / "test_img.jpg"
        ann_path = tmp_path / "test_img.txt"
        out_path = tmp_path / "labels" / "test_img.txt"

        # Create dummy 100x100 image
        img = Image.new("RGB", (100, 100), color="blue")
        img.save(img_path)

        # Annotations: 1 valid pedestrian, 1 ignored category (0), 1 valid car (cat 4)
        ann_content = (
            "10,10,20,30,1,1,0,0\n"
            "0,0,50,50,1,0,0,0\n"
            "40,40,30,30,1,4,0,0\n"
        )
        ann_path.write_text(ann_content)

        count = convert_visdrone_file(ann_path, img_path, out_path)

        assert count == 2
        assert out_path.exists()
        lines = out_path.read_text().strip().splitlines()
        assert len(lines) == 2

        # First line is pedestrian (cls 0)
        assert lines[0].startswith("0 ")
        # Second line is car (cls 3)
        assert lines[1].startswith("3 ")
