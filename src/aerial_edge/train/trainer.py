"""Training entry point with Ultralytics YOLO and MLflow tracking.

Why this script exists:
Provides a reproducible, parameter-controlled training pipeline for both Run A (full train set)
and Run B (curated/deduped train set). Fixes random seeds, logs hyperparameters, training curves,
and final validation metrics (mAP50, mAP50-95) to MLflow, and exports best.pt checkpoint.
"""

from pathlib import Path
from typing import Any

import mlflow
import torch
from ultralytics import YOLO, settings

from aerial_edge.train.dataset import generate_dataset_yaml
from aerial_edge.utils.seed import fix_random_seeds

# Disable Ultralytics' internal auto-MLflow callback so it does not collide
# with explicit, parameter-controlled MLflow run lifecycle and artifact logging.
settings.update({"mlflow": False})


def get_training_device(requested_device: Any) -> Any:
    """Resolve training device index or fallback if GPU is unavailable."""
    if torch.cuda.is_available():
        return requested_device  # e.g., 0 for Kaggle GPU
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_training(
    config: dict[str, Any],
    train_list: str | None = None,
    out_dir: str | None = None,
    resume: bool = False,
    run_name: str | None = None,
) -> dict[str, float]:
    """Execute YOLO training run with MLflow experiment tracking.

    Args:
        config: Parsed train.yaml dictionary.
        train_list: Optional path to text file containing subset of train images.
        out_dir: Output directory for weights and logs.
        resume: Whether to resume from last checkpoint.
        run_name: Optional MLflow run name.

    Returns:
        Dictionary of final validation metrics (mAP50, mAP50-95).
    """
    seed = int(config.get("seed", 42))
    fix_random_seeds(seed)

    model_arch = config["model"]["architecture"]
    imgsz = int(config["model"]["imgsz"])
    train_cfg = config["training"]
    epochs = int(train_cfg.get("epochs", 50))
    batch_size = int(train_cfg.get("batch_size", 16))
    workers = int(train_cfg.get("workers", 4))
    lr0 = float(train_cfg.get("lr0", 0.01))
    lrf = float(train_cfg.get("lrf", 0.01))
    patience = int(train_cfg.get("patience", 15))
    save_period = int(train_cfg.get("save_period", 10))

    device = get_training_device(train_cfg.get("device", 0))

    # Resolve output directory
    project_dir = Path(out_dir) if out_dir else Path("runs/train")
    project_dir.mkdir(parents=True, exist_ok=True)

    # Generate dynamic dataset YAML
    dataset_root = Path(
        config.get("dataset", {}).get("processed_dir", "data/processed/VisDrone2019-DET")
    )
    val_spec_raw = config.get("dataset", {}).get("val_list", "images/val")
    # If val_list points to a .txt file, resolve it to an absolute path so
    # Ultralytics does not incorrectly prepend the dataset_root to it.
    # Relative folder specs (e.g. "images/val") are left as-is so YOLO
    # resolves them against 'path' in the generated YAML as expected.
    if str(val_spec_raw).endswith(".txt"):
        val_spec: str | Path = Path(val_spec_raw).resolve()
    else:
        val_spec = val_spec_raw

    if train_list:
        train_spec = Path(train_list).resolve()
        effective_run_name = run_name or "run_b_deduped"
    else:
        train_spec = "images/train"
        effective_run_name = run_name or "run_a_full"

    data_yaml_path = project_dir / f"visdrone_{effective_run_name}.yaml"
    generate_dataset_yaml(
        output_yaml_path=data_yaml_path,
        dataset_root=dataset_root,
        train_spec=train_spec,
        val_spec=val_spec,
    )

    # MLflow Setup
    mlflow_cfg = config.get("mlflow", {})
    mlflow.set_tracking_uri(mlflow_cfg.get("tracking_uri", "mlruns"))
    mlflow.set_experiment(mlflow_cfg.get("experiment_name", "aerial-detection-edge"))

    with mlflow.start_run(run_name=effective_run_name):
        mlflow.log_params(
            {
                "model_architecture": model_arch,
                "imgsz": imgsz,
                "epochs": epochs,
                "batch_size": batch_size,
                "seed": seed,
                "lr0": lr0,
                "lrf": lrf,
                "train_set": "deduped" if train_list else "full",
                "train_list_path": str(train_list) if train_list else "none",
                "device": str(device),
            }
        )

        # Load Ultralytics YOLO model
        model = YOLO(model_arch)

        # Train model with explicit MLflow run
        results = model.train(
            data=str(data_yaml_path),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            workers=workers,
            device=device,
            seed=seed,
            project=str(project_dir),
            name=effective_run_name,
            exist_ok=True,
            resume=resume,
            lr0=lr0,
            lrf=lrf,
            patience=patience,
            save_period=save_period,
            plots=True,
        )

        # Extract final metrics
        map50 = float(results.results_dict.get("metrics/mAP50(B)", 0.0))
        map50_95 = float(results.results_dict.get("metrics/mAP50-95(B)", 0.0))
        precision = float(results.results_dict.get("metrics/precision(B)", 0.0))
        recall = float(results.results_dict.get("metrics/recall(B)", 0.0))

        metrics = {
            "mAP50": map50,
            "mAP50-95": map50_95,
            "precision": precision,
            "recall": recall,
        }
        mlflow.log_metrics(metrics)

        # Log best weights artifact if available
        best_pt = project_dir / effective_run_name / "weights" / "best.pt"
        if best_pt.exists():
            mlflow.log_artifact(str(best_pt), artifact_path="weights")

        return metrics
