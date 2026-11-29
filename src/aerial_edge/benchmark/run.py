"""Benchmark execution runner for ONNX model variants.

Why this script exists:
Evaluates FP32, FP16, and INT8 (naive and mixed-precision) models on pure forward-pass
latency and throughput under batch size 1. Merges runtime benchmarks with mAP accuracy
metrics from quantization evaluation, and exports results to results/benchmark.csv.
Supports running directly on host CPU and inside a resource-constrained Docker container.
"""

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from aerial_edge.benchmark.latency import benchmark_model_latency

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_benchmarking(
    model_path: Path,
    config: dict[str, Any],
    num_threads: int | None = None,
) -> dict[str, float]:
    """Run warm-up and timed latency evaluation for a single ONNX model."""
    bench_cfg = config.get("benchmark", {})
    return benchmark_model_latency(
        model_path=model_path,
        imgsz=int(bench_cfg.get("imgsz", 640)),
        warmup_runs=int(bench_cfg.get("warmup_runs", 20)),
        num_timed_runs=int(bench_cfg.get("num_timed_runs", 100)),
        num_threads=num_threads,
    )


def save_benchmarking_summary(
    variants: dict[str, tuple[Path, dict[str, float]]],
    accuracy_csv_path: Path,
    output_path: Path,
    device_label: str,
) -> pd.DataFrame:
    """Combine latency benchmarks with accuracy metrics and write/update summary CSV.

    If output_path already exists (e.g. from a prior host or edge run), rows for the current
    device_label are updated or appended, preserving other benchmarked environments.
    """
    rows = []
    for variant, (path, metrics) in variants.items():
        rows.append(
            {
                "variant": variant,
                "device": device_label,
                "model_size_mb": round(path.stat().st_size / (1024 * 1024), 4),
                **metrics,
            }
        )

    current_df = pd.DataFrame(rows)

    # Merge verified mAP accuracy metrics if available
    if accuracy_csv_path.exists():
        acc_df = pd.read_csv(accuracy_csv_path)
        if "variant" in acc_df.columns and "mAP50" in acc_df.columns:
            current_df = current_df.merge(
                acc_df[["variant", "mAP50", "mAP50-95"]], on="variant", how="left"
            )
    else:
        current_df["mAP50"] = 0.0
        current_df["mAP50-95"] = 0.0

    columns = [
        "variant",
        "device",
        "model_size_mb",
        "mAP50",
        "mAP50-95",
        "median_ms",
        "p95_ms",
        "fps",
    ]
    current_df = current_df[[col for col in columns if col in current_df.columns]]

    # If previous benchmark results exist, merge by (variant, device)
    if output_path.exists():
        try:
            existing_df = pd.read_csv(output_path)
            # Remove existing rows for the current device to overwrite with fresh runs
            retained_df = existing_df[existing_df["device"] != device_label]
            final_df = pd.concat([retained_df, current_df], ignore_index=True)
        except Exception as e:
            logger.warning(
                "Could not read existing benchmark file (%s), overwriting: %s", output_path, e
            )
            final_df = current_df
    else:
        final_df = current_df

    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(output_path, index=False)
    return current_df


def main() -> None:
    """CLI entrypoint for running benchmarks across all model variants."""
    project_root = Path(__file__).resolve().parents[3]

    parser = argparse.ArgumentParser(
        description="Benchmark ONNX model variants on edge or host CPU."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=project_root / "configs" / "benchmark.yaml",
        help="Path to benchmark configuration YAML.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=project_root / "models",
        help="Directory containing ONNX models.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=project_root / "results" / "benchmark.csv",
        help="Path to save benchmark results CSV.",
    )
    parser.add_argument(
        "--accuracy-csv",
        type=Path,
        default=None,
        help="Path to quantization accuracy CSV (defaults to quantization_accuracy.csv next to output-csv).",
    )
    parser.add_argument(
        "--simulated-edge",
        action="store_true",
        help="Flag to benchmark under simulated edge constraints (2 threads).",
    )
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.simulated_edge:
        num_threads = int(config.get("benchmark", {}).get("simulated_edge", {}).get("threads", 2))
        device_label = (
            config.get("benchmark", {})
            .get("simulated_edge", {})
            .get("device_label", "simulated edge (Docker 2 CPUs, 2GB RAM)")
        )
    else:
        num_threads = None
        device_label = (
            config.get("benchmark", {})
            .get("host", {})
            .get("device_label", "host CPU (Apple Silicon ARM64)")
        )

    model_candidates = {
        "onnx_fp32": args.models_dir / "best.onnx",
        "onnx_fp16": args.models_dir / "best_fp16.onnx",
        "onnx_int8_naive": args.models_dir / "best_int8_naive.onnx",
        "onnx_int8_mixed": args.models_dir / "best_int8_mixed.onnx",
    }

    variants = {}
    for name, path in model_candidates.items():
        if not path.exists():
            logger.warning("%s not found at %s, skipping.", name, path)
            continue
        logger.info(
            "Benchmarking %s on %s (threads=%s)...", name, device_label, num_threads or "auto"
        )
        metrics = run_benchmarking(path, config, num_threads=num_threads)
        variants[name] = (path, metrics)

    accuracy_csv = (
        args.accuracy_csv
        if args.accuracy_csv is not None
        else args.output_csv.parent / "quantization_accuracy.csv"
    )
    summary_df = save_benchmarking_summary(
        variants=variants,
        accuracy_csv_path=accuracy_csv,
        output_path=args.output_csv,
        device_label=device_label,
    )

    print("\nBenchmark Results Summary:")
    print(summary_df.to_markdown(index=False))


if __name__ == "__main__":
    main()
