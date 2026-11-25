from pathlib import Path
from typing import Any
import shutil
import torch
from ultralytics import YOLO
import onnx
from onnxconverter_common import float16


def get_exporting_device(requested_device: Any) -> Any:
    """Resolve exporting device index or fallback if GPU is unavailable."""
    if torch.cuda.is_available():
        return requested_device
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def export_to_onnx(model_path: Path, output_path: Path, imgsz: int=640, device: str="cpu") -> Path:
    model = YOLO(model_path)

    model_path = model.export(
        format="onnx",
        imgsz=imgsz,
        dynamic=False,
        simplify=True,
        device=get_exporting_device(device),
    )

    model_path = Path(model_path)

    if model_path.resolve() == output_path.resolve():
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(model_path, output_path)

    return output_path


def convert_to_fp16(input_onnx_path: Path, output_onnx_path: Path) -> Path:
    model = onnx.load(str(input_onnx_path))
    model_fp16 = float16.convert_float_to_float16(model, keep_io_types=True)
    onnx.save(model_fp16, str(output_onnx_path))

    return output_onnx_path
