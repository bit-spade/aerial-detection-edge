"""Unit tests for inference latency benchmarking and summary reporting.

Verifies:
- Pure latency benchmarking against a synthetic/minimal ONNX model.
- Validation behavior for non-existent model files and invalid run parameters.
- Merging logic in save_benchmarking_summary across host and edge devices.
"""

from pathlib import Path

import onnx
import pandas as pd
import pytest
from onnx import TensorProto, helper

from aerial_edge.benchmark.latency import benchmark_model_latency
from aerial_edge.benchmark.run import save_benchmarking_summary


@pytest.fixture
def synthetic_onnx_model(tmp_path: Path) -> Path:
    """Create a minimal valid ONNX identity model [1, 3, 64, 64] for fast unit testing."""
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 64, 64])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 64, 64])
    node = helper.make_node("Identity", inputs=["input"], outputs=["output"])
    graph = helper.make_graph([node], "test_graph", [input_tensor], [output_tensor])
    model = helper.make_model(graph, producer_name="pytest")
    model_path = tmp_path / "synthetic_model.onnx"
    onnx.save(model, str(model_path))
    return model_path


def test_benchmark_model_latency_synthetic(synthetic_onnx_model: Path) -> None:
    """Verify latency benchmark runs cleanly, returning required metrics."""
    metrics = benchmark_model_latency(
        model_path=synthetic_onnx_model,
        imgsz=64,
        warmup_runs=2,
        num_timed_runs=5,
        num_threads=1,
    )
    assert "median_ms" in metrics
    assert "p95_ms" in metrics
    assert "fps" in metrics
    assert metrics["median_ms"] >= 0.0
    assert metrics["p95_ms"] >= metrics["median_ms"]
    assert metrics["fps"] >= 0.0


def test_benchmark_model_latency_validation(tmp_path: Path) -> None:
    """Verify defensive exceptions on missing file or invalid iterations."""
    missing_path = tmp_path / "non_existent.onnx"
    with pytest.raises(FileNotFoundError):
        benchmark_model_latency(model_path=missing_path)

    existing_empty = tmp_path / "empty.onnx"
    existing_empty.touch()
    with pytest.raises(ValueError, match="num_timed_runs must be at least 1"):
        benchmark_model_latency(model_path=existing_empty, num_timed_runs=0)


def test_save_benchmarking_summary_merges_devices(tmp_path: Path) -> None:
    """Verify saving benchmark results preserves previous devices and merges mAP."""
    output_csv = tmp_path / "benchmark.csv"
    acc_csv = tmp_path / "quantization_accuracy.csv"

    # Create dummy accuracy CSV
    acc_df = pd.DataFrame(
        [
            {"variant": "onnx_fp32", "mAP50": 0.28, "mAP50-95": 0.16},
            {"variant": "onnx_int8", "mAP50": 0.27, "mAP50-95": 0.15},
        ]
    )
    acc_df.to_csv(acc_csv, index=False)

    dummy_model = tmp_path / "model.onnx"
    dummy_model.touch()

    # 1. Run for host
    host_variants = {
        "onnx_fp32": (dummy_model, {"median_ms": 15.0, "p95_ms": 17.0, "fps": 66.0}),
    }
    save_benchmarking_summary(
        variants=host_variants,
        accuracy_csv_path=acc_csv,
        output_path=output_csv,
        device_label="host CPU",
    )

    df_host = pd.read_csv(output_csv)
    assert len(df_host) == 1
    assert df_host.iloc[0]["device"] == "host CPU"
    assert df_host.iloc[0]["mAP50"] == 0.28

    # 2. Run for edge (should append/merge, keeping host)
    edge_variants = {
        "onnx_fp32": (dummy_model, {"median_ms": 45.0, "p95_ms": 48.0, "fps": 22.0}),
    }
    save_benchmarking_summary(
        variants=edge_variants,
        accuracy_csv_path=acc_csv,
        output_path=output_csv,
        device_label="simulated edge",
    )

    df_combined = pd.read_csv(output_csv)
    assert len(df_combined) == 2
    devices = set(df_combined["device"].tolist())
    assert devices == {"host CPU", "simulated edge"}
