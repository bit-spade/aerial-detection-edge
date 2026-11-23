"""CLI entrypoint for training aerial object detection model.

Usage:
    python -m aerial_edge.train.run --config configs/train.yaml
    python -m aerial_edge.train.run --config configs/train.yaml --train-list data/curated/train_deduped.txt --out-dir /kaggle/working/runs/run_b_deduped
"""

import argparse

import yaml

from aerial_edge.train.trainer import run_training


def main() -> None:
    """Parse CLI arguments and launch training."""
    parser = argparse.ArgumentParser(description="Train YOLO model on VisDrone dataset.")
    parser.add_argument(
        "--config", type=str, default="configs/train.yaml", help="Path to training config YAML."
    )
    parser.add_argument(
        "--train-list",
        type=str,
        default=None,
        help="Path to text file containing subset of image paths.",
    )
    parser.add_argument(
        "--out-dir", type=str, default=None, help="Output directory for runs and checkpoints."
    )
    parser.add_argument(
        "--run-name", type=str, default=None, help="Name for this run in MLflow and Ultralytics."
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume training from last checkpoint."
    )
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    metrics = run_training(
        config=config,
        train_list=args.train_list,
        out_dir=args.out_dir,
        resume=args.resume,
        run_name=args.run_name,
    )
    print("Training finished successfully. Final metrics:", metrics)


if __name__ == "__main__":
    main()
