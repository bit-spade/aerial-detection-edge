"""Static INT8 QDQ quantization with calibration and mixed-precision fallback.

Why this module exists:
Static quantization maps continuous 32-bit floats to 8-bit integers using scale and
zero-point parameters. Using QDQ format (QuantizeLinear / DequantizeLinear) allows the
runtime engine to fuse operations into fast INT8 SIMD vector kernels on edge CPUs.
Calibrating on 200 training images avoids test-set leakage, while selectively keeping
the detection head in FP32 prevents bounding-box coordinate precision collapse.
"""

from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from PIL import Image


def letterbox(image: Image.Image, target_size: int) -> np.ndarray:
    """Resize image with letterboxing to match Ultralytics preprocessing.

    Why this function exists:
    Ultralytics validation pipeline uses letterboxing (scale-then-pad) to preserve
    aspect ratio. Using plain square resize for calibration produces different spatial
    statistics, miscalibrating INT8 activation ranges. This function replicates the
    letterbox transform so calibration geometry exactly matches inference geometry.

    Returns:
        Float32 CHW array in [0, 1], ready for the ONNX model input.
    """
    orig_w, orig_h = image.size
    scale = target_size / max(orig_w, orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)

    # Pad to square with grey (114/255 is Ultralytics default pad value)
    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))

    arr = np.array(canvas, dtype=np.float32) / 255.0  # (H, W, 3)
    arr = np.transpose(arr, (2, 0, 1))  # (3, H, W)
    return arr


def get_nodes_to_exclude(onnx_path: Path) -> list[str]:
    """Identify sensitive final detection head nodes to keep in FP32.

    Why this function exists:
    YOLO's regression head outputs box offsets and class logits with high dynamic range.
    Quantizing these layers to 8-bit causes coordinates to round to zero, collapsing mAP.
    Excluding them preserves detection accuracy while quantizing the compute-heavy backbone.
    """
    model = onnx.load(str(onnx_path))
    excluded = [
        node.name
        for node in model.graph.node
        if "model.23" in node.name or "dfl" in node.name.lower()
    ]
    return excluded


class VisDroneCalibrationDataReader(CalibrationDataReader):
    """Iterator providing preprocessed calibration images to ONNX Runtime.

    Why this class exists:
    Static quantization requires observing intermediate activation value distributions
    across representative drone images to determine optimal clipping thresholds.
    """

    def __init__(self, image_paths: list[Path], imgsz: int = 640, input_name: str = "images"):
        self.image_paths: list[Path] = image_paths
        self.n_imgs: int = len(image_paths)
        self.imgsz: int = imgsz
        self.input_name: str = input_name
        self.index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        """Return next preprocessed image tensor or None when calibration completes."""
        if self.index >= self.n_imgs:
            return None

        image_path = self.image_paths[self.index]
        self.index += 1
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            # Use letterboxing to match Ultralytics inference preprocessing exactly.
            # Plain square resize (the previous approach) changed the aspect ratio,
            # which shifted activation value distributions and miscalibrated INT8 ranges.
            arr = letterbox(img, self.imgsz)  # (3, imgsz, imgsz), float32 in [0,1]

        arr = np.expand_dims(arr, axis=0)  # (1, 3, imgsz, imgsz)
        return {self.input_name: arr}


def quantize_to_int8(
    input_onnx_path: Path,
    output_int8_path: Path,
    calibration_image_paths: list[Path],
    imgsz: int = 640,
    exclude_sensitive_layers: bool = True,
) -> Path:
    """Quantize an FP32 ONNX model to INT8 QDQ format using static calibration.

    Why this function exists:
    Generates both naive INT8 (full network) and mixed-precision INT8 (backbone INT8,
    detection head FP32) to benchmark size, speed, and accuracy tradeoffs.
    """
    calibration_data_reader = VisDroneCalibrationDataReader(calibration_image_paths, imgsz)

    output_int8_path.parent.mkdir(parents=True, exist_ok=True)

    nodes_to_exclude = get_nodes_to_exclude(input_onnx_path) if exclude_sensitive_layers else None

    quantize_static(
        model_input=str(input_onnx_path),
        model_output=str(output_int8_path),
        calibration_data_reader=calibration_data_reader,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        calibrate_method=CalibrationMethod.MinMax,
        nodes_to_exclude=nodes_to_exclude,
    )

    return output_int8_path
