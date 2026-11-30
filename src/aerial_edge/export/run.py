"""Orchestration script for ONNX model export, quantization, and evaluation.

Why this script exists:
Serves as the entrypoint for Step 5. Exports FP32 baseline, FP16 half-precision,
naive INT8, and mixed-precision INT8, then evaluates all 4 variants on the VisDrone
validation set using identical metrics (mAP50, mAP50-95) to quantify precision tradeoffs.
"""

import argparse
from itertools import islice
from pathlib import Path

import pandas as pd
import yaml
from ultralytics import YOLO

from aerial_edge.export.exporter import convert_to_fp16, export_to_onnx
from aerial_edge.export.quantize import quantize_to_int8
from aerial_edge.train.dataset import generate_dataset_yaml


def run(
    model_path: Path,
    model_onnx_path: Path,
    model_onnx_fp16_path: Path,
    model_onnx_int8_naive_path: Path,
    model_onnx_int8_mixed_path: Path,
    calibration_image_paths: list[Path],
    imgsz: int = 640,
    device: str = "cpu",
) -> None:
    # 1. Export clean FP32 ONNX model
    export_to_onnx(model_path, model_onnx_path, imgsz, half=False, device=device)

    # 2. Quantize FP32 -> INT8 (quantize_static requires an FP32 model to calibrate float ranges)
    quantize_to_int8(
        model_onnx_path,
        model_onnx_int8_naive_path,
        calibration_image_paths,
        imgsz,
        exclude_sensitive_layers=False,
    )

    # 3. Quantize FP32 -> INT8 (quantize_static requires an FP32 model to calibrate float ranges,
    # exclude sensitive layers to preserve accuracy)
    quantize_to_int8(
        model_onnx_path,
        model_onnx_int8_mixed_path,
        calibration_image_paths,
        imgsz,
        exclude_sensitive_layers=True,
    )

    # 4. Export native FP16 ONNX model
    convert_to_fp16(model_path, model_onnx_fp16_path, imgsz=imgsz, device=device)


def evaluate_onnx(model_path: Path, data_yaml: Path, imgsz: int) -> dict[str, float]:
    model = YOLO(str(model_path), task="detect")
    metrics = model.val(data=str(data_yaml), imgsz=imgsz, device="cpu")
    return {
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
    }


def save_quantization_summary(
    variants: dict[str, tuple[Path, dict[str, float]]],
    output_path: Path,
    baseline_variant: str = "onnx_fp32",
) -> pd.DataFrame:
    rows = []

    for variant, (path, metrics) in variants.items():
        rows.append(
            {
                "variant": variant,
                "model_size_mb": path.stat().st_size / (1024 * 1024),
                **metrics,
            }
        )

    df = pd.DataFrame(rows)

    baseline = df.loc[df["variant"] == baseline_variant].iloc[0]
    df["mAP50_drop"] = baseline["mAP50"] - df["mAP50"]
    df["mAP50_95_drop"] = baseline["mAP50-95"] - df["mAP50-95"]

    columns = [
        "variant",
        "model_size_mb",
        "mAP50",
        "mAP50-95",
        "mAP50_drop",
        "mAP50_95_drop",
    ]
    df = df[columns].round(4)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    return df


def main() -> None:
    """CLI entrypoint for ONNX export, quantization, and evaluation."""
    parser = argparse.ArgumentParser(
        description="Export YOLO model to ONNX variants and evaluate quantization accuracy."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/export.yaml",
        help="Path to export configuration YAML.",
    )
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    project_root_path = Path(__file__).resolve().parents[3]

    model_path = project_root_path / config["model"]["weights"]
    imgsz = int(config["model"]["imgsz"])
    device = config["model"]["device"]

    model_onnx_path = project_root_path / config["export"]["onnx_fp32"]
    model_onnx_fp16_path = project_root_path / config["export"]["onnx_fp16"]
    model_onnx_int8_naive_path = project_root_path / config["export"]["onnx_int8_naive"]
    model_onnx_int8_mixed_path = project_root_path / config["export"]["onnx_int8_mixed"]

    train_list_path = project_root_path / config["calibration"]["train_list"]
    n_cal = int(config["calibration"]["n_images"])
    with open(train_list_path, encoding="utf-8") as f:
        clean_lines = (line.strip() for line in f if line.strip())
        calibration_image_paths = [
            Path(p) if Path(p).is_absolute() else project_root_path / p
            for p in islice(clean_lines, n_cal)
        ]

    data_yaml_path = project_root_path / config["output"]["data_yaml"]
    output_csv_path = project_root_path / config["output"]["accuracy_csv"]
    dataset_root = project_root_path / config["dataset"]["processed_dir"]
    val_spec = config["dataset"].get("val_list", "images/val")

    run(
        model_path=model_path,
        model_onnx_path=model_onnx_path,
        model_onnx_fp16_path=model_onnx_fp16_path,
        model_onnx_int8_naive_path=model_onnx_int8_naive_path,
        model_onnx_int8_mixed_path=model_onnx_int8_mixed_path,
        calibration_image_paths=calibration_image_paths,
        imgsz=imgsz,
        device=device,
    )

    generate_dataset_yaml(
        output_yaml_path=data_yaml_path,
        dataset_root=dataset_root,
        train_spec="images/train",
        val_spec=val_spec,
    )

    variants = {
        "onnx_fp32": (model_onnx_path, evaluate_onnx(model_onnx_path, data_yaml_path, imgsz)),
        "onnx_fp16": (
            model_onnx_fp16_path,
            evaluate_onnx(model_onnx_fp16_path, data_yaml_path, imgsz),
        ),
        "onnx_int8_naive": (
            model_onnx_int8_naive_path,
            evaluate_onnx(model_onnx_int8_naive_path, data_yaml_path, imgsz),
        ),
        "onnx_int8_mixed": (
            model_onnx_int8_mixed_path,
            evaluate_onnx(model_onnx_int8_mixed_path, data_yaml_path, imgsz),
        ),
    }

    df = save_quantization_summary(
        variants=variants,
        output_path=output_csv_path,
        baseline_variant="onnx_fp32",
    )
    print(df)


if __name__ == "__main__":
    main()
