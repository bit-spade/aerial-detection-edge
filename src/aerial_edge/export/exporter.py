"""ONNX export and FP16 conversion utilities.

Why this module exists:
PyTorch models carry Python runtime overhead and dynamic graphs. Exporting to ONNX
creates a static computational graph optimized for inference with ONNX Runtime.
Exporting FP16 directly via PyTorch (`quantize=16`) ensures Resize/Upsample operators
are correctly typed without broken Float32/Float16 Cast mismatches.
"""

import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO


def get_exporting_device(requested_device: Any) -> Any:
    """Resolve exporting device index or fallback if GPU is unavailable."""
    if torch.cuda.is_available():
        return requested_device
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def export_to_onnx(
    model_path: Path,
    output_path: Path,
    imgsz: int = 640,
    half: bool = False,
    device: str = "cpu",
) -> Path:
    """Export PyTorch YOLO model directly to ONNX format (FP32 or native FP16).

    Why this function exists:
    Exporting directly from PyTorch with `half=True` ensures that YOLO's upsampling
    operators (Resize nodes at layers 11 and 14) are exported with valid half-precision
    tensors without introducing illegal Float/Float16 Cast mismatches.
    """
    target_path = output_path.resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # Ultralytics writes an ONNX file adjacent to the weights by default.  Export
    # from a temporary copy so the FP16 export cannot overwrite the FP32 artifact
    # (both source from the same `best.pt` filename).
    with tempfile.TemporaryDirectory(prefix="onnx-export-", dir=target_path.parent) as tmp_dir:
        staged_weights = Path(tmp_dir) / model_path.name
        shutil.copy2(model_path, staged_weights)
        exported_path = Path(
            YOLO(staged_weights).export(
                format="onnx",
                imgsz=imgsz,
                dynamic=False,
                simplify=True,
                quantize=16 if half else None,
                device=device,
            )
        )
        shutil.copy2(exported_path, target_path)

    return output_path


def convert_to_fp16(
    model_path: Path,
    output_onnx_path: Path,
    imgsz: int = 640,
    device: str = "cpu",
) -> Path:
    """Generate an FP16 ONNX model natively from the trained PyTorch weights."""
    return export_to_onnx(
        model_path=model_path,
        output_path=output_onnx_path,
        imgsz=imgsz,
        half=True,
        device=device,
    )
