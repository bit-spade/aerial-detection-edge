"""VisDrone annotation parsing and YOLO format conversion utilities.

Why this module exists:
VisDrone raw annotations store absolute bounding box coordinates [bbox_left, bbox_top, bbox_width, bbox_height]
along with confidence score, object category, truncation, and occlusion. YOLO models require
normalized center coordinates [class_id, x_center, y_center, width, height] bounded strictly in [0, 1].
Additionally, category 0 ('ignored regions') and category 11 ('others') must be filtered out,
mapping target classes 1..10 to YOLO zero-indexed 0..9.
"""

from pathlib import Path
from typing import NamedTuple

from PIL import Image


VISDRONE_CLASSES = [
    "pedestrian",       # 1 -> 0
    "people",           # 2 -> 1
    "bicycle",          # 3 -> 2
    "car",              # 4 -> 3
    "van",              # 5 -> 4
    "truck",            # 6 -> 5
    "tricycle",         # 7 -> 6
    "awning-tricycle",   # 8 -> 7
    "bus",              # 9 -> 8
    "motor",            # 10 -> 9
]


class YoloBox(NamedTuple):
    """Normalized YOLO bounding box representation."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def to_yolo_line(self) -> str:
        """Format as a single YOLO label text line."""
        return (
            f"{self.class_id} "
            f"{self.x_center:.6f} "
            f"{self.y_center:.6f} "
            f"{self.width:.6f} "
            f"{self.height:.6f}"
        )


def convert_visdrone_bbox_to_yolo(
    raw_row: list[str] | list[int] | list[float],
    img_width: int,
    img_height: int,
) -> YoloBox | None:
    """Convert a single VisDrone annotation line into a normalized YOLO box.

    VisDrone format:
        <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<category>,<truncation>,<occlusion>

    Rules:
        - score == 0 indicates 'ignored region' -> skip (returns None)
        - category == 0 ('ignored') or category > 10 ('others') -> skip (returns None)
        - category 1..10 is mapped to 0..9
        - Bounding boxes are clipped to image boundaries and normalized to [0, 1]
    """
    if len(raw_row) < 6:
        return None

    score = int(raw_row[4])
    # In VisDrone detection benchmark, score=0 means regions not considered in evaluation
    if score == 0:
        return None

    category = int(raw_row[5])
    # Target categories are strictly 1 through 10
    if category < 1 or category > 10:
        return None

    class_id = category - 1

    x_left = float(raw_row[0])
    y_top = float(raw_row[1])
    w = float(raw_row[2])
    h = float(raw_row[3])

    if w <= 0 or h <= 0 or img_width <= 0 or img_height <= 0:
        return None

    # Clip coordinates to valid image boundaries to handle noisy drone edge annotations
    x_min = max(0.0, min(x_left, float(img_width)))
    y_min = max(0.0, min(y_top, float(img_height)))
    x_max = max(0.0, min(x_left + w, float(img_width)))
    y_max = max(0.0, min(y_top + h, float(img_height)))

    clipped_w = x_max - x_min
    clipped_h = y_max - y_min

    # Discard degenerate zero-area boxes after clipping
    if clipped_w <= 0.0 or clipped_h <= 0.0:
        return None

    dw = 1.0 / img_width
    dh = 1.0 / img_height

    x_center = (x_min + clipped_w / 2.0) * dw
    y_center = (y_min + clipped_h / 2.0) * dh
    norm_w = clipped_w * dw
    norm_h = clipped_h * dh

    # Final sanity clamp to avoid 1.000001 due to floating point inaccuracies
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    norm_w = max(0.0, min(1.0, norm_w))
    norm_h = max(0.0, min(1.0, norm_h))

    return YoloBox(class_id, x_center, y_center, norm_w, norm_h)


def convert_visdrone_file(
    annotation_path: Path,
    image_path: Path,
    output_label_path: Path,
) -> int:
    """Parse one VisDrone text file and write the corresponding YOLO format label file.

    Returns the number of valid bounding boxes written.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Associated image file does not exist: {image_path}")

    with Image.open(image_path) as img:
        img_width, img_height = img.size

    lines: list[str] = []
    if annotation_path.exists():
        content = annotation_path.read_text(encoding="utf-8").strip()
        for line in content.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            box = convert_visdrone_bbox_to_yolo(parts, img_width, img_height)
            if box is not None:
                lines.append(box.to_yolo_line())

    output_label_path.parent.mkdir(parents=True, exist_ok=True)
    if lines:
        output_label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        # Create empty file for background / negative samples as expected by YOLO
        output_label_path.write_text("", encoding="utf-8")

    return len(lines)
