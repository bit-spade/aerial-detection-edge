"""Unit tests for exported ONNX models and quantization shapes.

Verifies:
- ONNX model graph validity using onnx.checker
- Static input tensor dimensions matching [1, 3, 640, 640]
- Expected output shape matching YOLO11 detection tensor [1, 14, 8400]
"""

from pathlib import Path

import onnx

from aerial_edge.export import exporter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"


def test_exported_fp32_onnx_graph() -> None:
    """Verify FP32 ONNX model exists, is valid, and has correct static shapes."""
    fp32_path = MODELS_DIR / "best.onnx"
    assert fp32_path.exists(), f"FP32 ONNX model missing at {fp32_path}"

    model = onnx.load(str(fp32_path))
    onnx.checker.check_model(model)

    # Check input shape: [1, 3, 640, 640]
    inputs = model.graph.input
    assert len(inputs) == 1
    input_shape = [dim.dim_value for dim in inputs[0].type.tensor_type.shape.dim]
    assert input_shape == [1, 3, 640, 640]

    # Check output shape: [1, 14, 8400] (4 bbox coordinates + 10 classes = 14)
    outputs = model.graph.output
    assert len(outputs) == 1
    output_shape = [dim.dim_value for dim in outputs[0].type.tensor_type.shape.dim]
    assert output_shape == [1, 14, 8400]


def test_exported_mixed_int8_onnx_graph() -> None:
    """Verify mixed-precision INT8 model contains QuantizeLinear operators."""
    int8_path = MODELS_DIR / "best_int8_mixed.onnx"
    if not int8_path.exists():
        int8_path = MODELS_DIR / "best_int8.onnx"

    assert int8_path.exists(), f"INT8 ONNX model missing at {int8_path}"

    model = onnx.load(str(int8_path))
    onnx.checker.check_model(model)

    op_types = {node.op_type for node in model.graph.node}
    assert "QuantizeLinear" in op_types or "DequantizeLinear" in op_types


def test_export_uses_isolated_staging_directory(tmp_path: Path, monkeypatch) -> None:
    """FP16 export must not overwrite the FP32 ONNX emitted beside the source weights."""
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    output = tmp_path / "best_fp16.onnx"
    exported_from: list[Path] = []

    class FakeModel:
        def export(self, **_kwargs) -> str:
            source = exported_from[0]
            generated = source.with_suffix(".onnx")
            generated.write_bytes(b"fp16-model")
            return str(generated)

    def fake_yolo(model_path: Path) -> FakeModel:
        exported_from.append(Path(model_path))
        return FakeModel()

    monkeypatch.setattr(exporter, "YOLO", fake_yolo)

    exporter.export_to_onnx(weights, output, half=True)

    assert output.read_bytes() == b"fp16-model"
    assert exported_from[0].parent != weights.parent
    assert not weights.with_suffix(".onnx").exists()
