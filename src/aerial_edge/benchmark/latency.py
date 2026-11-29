"""Inference latency and throughput benchmarking for ONNX models.

Why this module exists:
Measures pure model forward-pass latency under batch size 1 using monotonic
clock timers (time.perf_counter). Isolating the forward pass directly evaluates
the impact of FP32, FP16, and INT8 quantization on kernel execution and CPU cache
behavior, without noise from OpenCV pre-processing or variable detection counts in NMS.
"""

import logging
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)


def benchmark_model_latency(
    model_path: Path,
    imgsz: int = 640,
    warmup_runs: int = 20,
    num_timed_runs: int = 100,
    num_threads: int | None = None,
) -> dict[str, float]:
    """Benchmark ONNX model forward pass latency and throughput under batch size 1.

    Args:
        model_path: Path to the .onnx model file.
        imgsz: Model input spatial dimension (default: 640).
        warmup_runs: Number of un-timed warmup runs to prime CPU caches and JIT.
        num_timed_runs: Number of timed benchmark iterations.
        num_threads: Optional thread pool size (e.g. 2 for simulated edge).

    Returns:
        Dictionary containing median_ms, p95_ms, and fps.

    Raises:
        FileNotFoundError: If the model file does not exist.
        ValueError: If num_timed_runs is less than 1.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model not found at {model_path}")
    if num_timed_runs < 1:
        raise ValueError(f"num_timed_runs must be at least 1, got {num_timed_runs}")

    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session_options.log_severity_level = 3  # Error level only to prevent benchmark stdout noise

    if num_threads:
        session_options.intra_op_num_threads = num_threads
        session_options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(model_path),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )

    inputs = session.get_inputs()
    input_name = inputs[0].name
    input_shape = inputs[0].shape

    # Derive input dimensions safely (handling dynamic or None batch sizes)
    batch_size = 1
    channels = input_shape[1] if len(input_shape) > 1 and isinstance(input_shape[1], int) else 3
    h = input_shape[2] if len(input_shape) > 2 and isinstance(input_shape[2], int) else imgsz
    w = input_shape[3] if len(input_shape) > 3 and isinstance(input_shape[3], int) else imgsz

    dummy_input = np.zeros((batch_size, channels, h, w), dtype=np.float32)

    logger.debug(
        "Priming caches for %s with %d warmup runs (shape: %s)...",
        model_path.name,
        warmup_runs,
        dummy_input.shape,
    )
    for _ in range(warmup_runs):
        session.run(None, {input_name: dummy_input})

    # Timed benchmark iterations with monotonic high-resolution timer
    latencies: list[float] = []
    for _ in range(num_timed_runs):
        start = time.perf_counter()
        session.run(None, {input_name: dummy_input})
        end = time.perf_counter()
        latencies.append((end - start) * 1000.0)

    median_ms = float(np.median(latencies))
    p95_ms = float(np.percentile(latencies, 95))
    fps = 1000.0 / median_ms if median_ms > 0 else 0.0

    return {
        "median_ms": round(median_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "fps": round(fps, 1),
    }
