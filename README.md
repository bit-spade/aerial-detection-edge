# Aerial Detection Edge: Drone Vision Optimization Pipeline

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Search-dc244c.svg)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20%7C%20INT8-orange.svg)
![Docker](https://img.shields.io/badge/docker-2%20CPUs%20%7C%202GB-2496ED.svg?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green.svg)

An end-to-end edge computer vision pipeline designed for real-time object detection in aerial drone imagery. Built around the **VisDrone2019-DET** benchmark, this project covers the full engineering lifecycle: embedding-based data curation, reproducible YOLO training, static ONNX quantization, and latency benchmarking under simulated edge hardware constraints (Docker limited to 2 CPUs and 2 GB RAM).

---

## The Problem: Drone Vision on Edge Hardware

Deploying object detection on commercial drones or edge compute modules (e.g. Raspberry Pi, low-power companion computers, or budget ARM SBCs) introduces two primary bottlenecks:

1. **Tiny Object Domination**: Drone cameras operate at high altitudes and wide angles. In VisDrone, **60.5% of objects are smaller than 32×32 pixels** (cars, pedestrians, bicycles). Standard downscaling to 640×640 reduces tiny features to just a handful of pixels.
2. **Compute & Thermal Envelopes**: Drone companion computers operate under strict size, weight, and power (SWaP) constraints. FP32 models struggle to hit 30 FPS on multi-core CPU budgets without throttling or draining flight batteries.

This project investigates how far we can push a lightweight detector (**YOLO11n**, 2.6M parameters) using data-centric curation and mixed-precision INT8 quantization to cross the **30 FPS real-time threshold** on a 2-CPU constraint while preserving small-object detection accuracy.

---

## Key Results at a Glance

### 1. Edge Benchmark Comparison (Batch Size = 1)
All latency and throughput numbers are measured using ONNX Runtime with monotonic timers (`time.perf_counter`), 20 un-timed warmups, and 100 timed iterations, evaluated against the clean validation split (`val_clean.txt`).

| Variant | Precision | Model Size | mAP50 | mAP50-95 | Host Median (Apple Silicon) | Host FPS | Edge Median (Docker 2 CPUs, 2GB) | Edge p95 | Edge FPS |
|---|---|---|---|---|---|---|---|---|---|
| `onnx_fp32` | FP32 | 10.18 MB | 0.2847 | 0.1599 | 16.52 ms | 60.5 | 45.73 ms | 48.62 ms | 21.9 |
| `onnx_fp16` | FP16 | 5.14 MB | 0.2847 | 0.1599 | 15.33 ms | 65.2 | 43.86 ms | 45.49 ms | 22.8 |
| `onnx_int8_naive` | INT8 (Full) | 3.07 MB | 0.0000 | 0.0000 | 11.63 ms | 86.0 | 18.09 ms | 18.91 ms | 55.3 |
| **`onnx_int8_mixed`** | **INT8 (Mixed)** | **4.31 MB** | **0.2750** | **0.1547** | **13.08 ms** | **76.4** | **28.76 ms** | **30.13 ms** | **34.8** |

> **Key Edge Finding**: On 2 CPUs, FP32 falls short of video frame rates at 21.9 FPS. Naive INT8 quantization runs at 55.3 FPS but causes total regression collapse (0.0000 mAP). By selectively keeping the detection head in FP32 and quantizing the backbone and neck to INT8, **`onnx_int8_mixed` achieves 34.8 FPS (28.76 ms)**—a **1.59× speedup** that crosses the 30 FPS real-time barrier while retaining **96.7% of baseline accuracy** (only a 0.0052 drop in mAP50-95). *(Note: ONNX FP32 scores 0.2847 mAP50 vs. 0.2975 for PyTorch Run B because PyTorch validation uses rectangular batching (`rect=True`) during training, whereas the exported ONNX model is evaluated at fixed `640×640` square inputs.)*

---

### 2. Data Curation & Training Comparison (Kaggle T4, 25 Epochs, Clean Val)

| Experiment | Training Images | Removed Duplicates | Val Leakage Pairs | Best Epoch | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|---|---|
| **Run A (Full Train)** | 6,471 | 0 | 9 (excluded) | 25 | 0.4107 | 0.3123 | 0.2964 | 0.1646 |
| **Run B (Curated / Deduped)** | 6,375 | 96 (1.48%) | 9 (excluded) | 25 | 0.4188 | 0.3150 | 0.2975 | 0.1649 |

> **Curation Finding**: Removing 96 near-duplicate consecutive video frames via DINOv2 cosine similarity saved training time while achieving the **same accuracy with 1.5% fewer images** on the clean validation split (0.1649 vs 0.1646 mAP50-95 from a single seed—no measurable difference).

---

## Architecture & Engineering Pipeline

```
Raw VisDrone Videos / Frames
            │
            ▼
┌────────────────────────────────────────┐
│ 1. Data Processing & DVC Pipeline      │
│  - Convert 8-col VisDrone to YOLO      │
│  - Filter ignored classes (0 & 11)     │
│  - Calculate bbox size distribution    │
└───────────────────┬────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────┐
│ 2. Embedding-Based Curation (DINOv2)   │
│  - Extract 384-d L2-normalized vectors │
│  - Index into local Qdrant collection  │
│  - Prune near-duplicate frames (>0.95) │
│  - Identify train/val video leakage    │
└───────────────────┬────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────┐
│ 3. Model Training & MLflow Tracking    │
│  - YOLO11n on curated train set        │
│  - Fixed seed (42),                    │
│       optimizer: auto, 25 epochs       │
│  - Log parameters & metrics to SQLite  │
└───────────────────┬────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────┐
│ 4. ONNX Export & Calibration Engine    │
│  - Export FP32 static ONNX[1,3,640,640]│
│  - Static QDQ calibration (200 images) │
│  - Layer exclusion (exclude /model.23) │
└───────────────────┬────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────┐
│ 5. Simulated Edge Benchmarking         │
│  - Docker container (2 CPUs, 2GB RAM)  │
│  - Monotonic clock timing, batch size 1│
│  - Export benchmark.csv                │
└────────────────────────────────────────┘
```

---

## Deep Dive: What Went Wrong & Engineering Lessons

### 1. The INT8 Detection Head Collapse (0.0000 mAP)
When running initial static INT8 quantization on the exported ONNX model, validation mAP dropped to flat zero.
- **Root Cause**: YOLO detection heads (`/model.23` in YOLO11) concatenate bounding-box coordinates (`0–640` px) and class confidence scores (`0.0–1.0`) into a single `(1, 14, 8400)` output tensor. Quantizing the head with a single shared INT8 scale causes the large box-coordinate range to dominate the scale, rounding all class scores down to `0.0` (verified by inspecting the raw `best_int8_naive.onnx` output tensor).
- **Solution**: Implemented selective node exclusion in `src/aerial_edge/export/quantize.py`. All operator nodes associated with `/model.23` were extracted and kept in FP32, while allowing all convolutional layers in the backbone and PAN-FPN neck to be quantized to INT8. This recovered mAP from 0.0000 back to 0.1547 (within 0.5% of baseline) while keeping the 37.1% latency reduction.

### 2. Video Frame Leakage Between Splits
Drones capture video at 30+ frames per second. Naively splitting drone sequences into random train/validation sets leads to massive data leakage, as adjacent frames from the exact same flight segment appear in both sets.
- By computing cosine similarity between train and val DINOv2 embeddings, 9 leaked pairs were identified 9 from identical flight trajectories. The 9 contaminated val images are written to `data/curated/val_clean.txt` and excluded from evaluation, preventing false confidence in validation metrics.

### 3. Resolution vs. Latency Tradeoff
Over 60% of ground-truth objects in VisDrone are smaller than 32×32 px. While downsampling images to 640×640 allowed achieving 34.8 FPS on 2 CPUs, it physically destroys small-object details (many pedestrians become 2×3 pixel patches).
- **Future Extension**: For deployment on hardware with dedicated NPUs/GPUs (such as an NVIDIA Jetson Orin Nano), the logical progression is to implement **SAHI (Slicing Aided Hyper Inference)** or train at 1280×1280 resolution. Slicing maintains high resolution for tiny targets without resizing artifacts.

---

## Project Structure

```
aerial-detection-edge/
├── configs/                     # Config-driven experiments
│   ├── benchmark.yaml           # Latency iterations & edge resource constraints
│   ├── curation.yaml            # DINOv2 model & cosine similarity thresholds
│   ├── data.yaml                # Raw paths, splits, and size bins (<32px, 32-96px, >96px)
│   ├── export.yaml              # Calibration dataset size and exclusion rules
│   └── train.yaml               # Training hyperparameters & MLflow URI
├── docker/
│   ├── Dockerfile.inference     # Minimal Debian runtime for ARM64 CPU benchmarking
│   └── run_benchmark.sh         # One-click cgroup-constrained edge evaluation
├── models/                      # Exported weights & ONNX graphs
├── results/                     # Tracked experimental artifacts & CSV reports
│   ├── benchmark.csv            # Final consolidated host vs edge numbers
│   ├── dataset_stats.csv        # Bbox scale breakdown
│   ├── quantization_accuracy.csv# mAP across FP32, FP16, and INT8 variants
│   ├── training_comparison.csv  # Run A vs Run B comparison
│   └── val_leakage_pairs.csv    # Cross-split leakage pairs
├── src/aerial_edge/
│   ├── benchmark/               # Latency profiling & summary merging
│   ├── curation/                # DINOv2 embedding extractor & Qdrant indexer
│   ├── data/                    # VisDrone to YOLO conversion & stats
│   ├── export/                  # ONNX export & mixed-precision QDQ quantizer
│   └── train/                   # YOLO11n trainer & MLflow tracking
└── tests/                       # 15 unit tests covering conversion, curation, export, benchmark
```

---

## Reproducing the Project

### 1. Prerequisites & Installation
This project uses [uv](https://github.com/astral-sh/uv) for fast, deterministic dependency resolution on Python 3.11.

```bash
# Clone the repository
git clone https://github.com/bit-spade/aerial-detection-edge.git
cd aerial-detection-edge

# Create virtual environment and sync dependencies
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### 2. Run Quality Checks
```bash
# Lint and format check
ruff check .
ruff format --check .

# Run full test suite (15 unit tests)
pytest tests/
```

### 3. Data Preparation & Curation
```bash
# Convert VisDrone annotations and generate size distributions
python -m aerial_edge.data.prepare

# Run DINOv2 embedding extraction and Qdrant deduplication
python -m aerial_edge.curation.run --config configs/curation.yaml
```

### 4. ONNX Export & Calibration
```bash
# Export FP32, FP16, and generate calibrated mixed-precision INT8 model
python -m aerial_edge.export.run
```

### 5. Benchmark: Host CPU vs. Simulated Edge

#### Host CPU Benchmark:
```bash
python -m aerial_edge.benchmark.run
```

#### Simulated Edge Benchmark (Docker 2 CPUs, 2 GB RAM):
```bash
./docker/run_benchmark.sh
```

Both runs write to `results/benchmark.csv`. Existing rows for the same device label are replaced with fresh measurements, while rows from other environments are preserved, creating the complete comparison table.

---

## Benchmark Environment & Known Limitations

> [!IMPORTANT]
> **These are not Raspberry Pi or Jetson benchmarks.** The "Host" column is an Apple Silicon Mac (M-series) running ONNX Runtime on the CPU provider. The "Edge" column is a Docker container on the same host, constrained to 2 vCPUs and 2 GB RAM via cgroups v2. This simulates _resource pressure_ (scheduler contention, memory limits), not actual ARM/Jetson silicon or a thermal-limited embedded system. Numbers will differ on real edge hardware.

### Known Limitations

- **Val split contamination (mitigated):** 9 val images with cosine similarity ≥ 0.95 to train images are excluded via `data/curated/val_clean.txt`. All checked-in training and ONNX evaluation metrics are evaluated on this clean validation split. Absolute numbers should still be confirmed on a fully independent held-out set.
- **Calibration geometry mismatch (fixed):** INT8 calibration uses Ultralytics-compatible letterboxing. All checked-in INT8 results were calibrated and evaluated after this correction.
- **Dataset provenance:** This project uses the [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) dataset. Download and licensing are governed by the VisDrone dataset terms. Raw data is not included in this repository.
- **Disk / RAM requirements:** Embedding extraction requires ~4 GB RAM. Full training requires a GPU (Kaggle T4 recommended). ONNX export and benchmarking run on CPU only.
- **Model weights:** The DVC training artifact is `runs/train/run_b_deduped/weights/best.pt`; it is not committed. Run `dvc repro` to reproduce the pipeline from raw data to benchmark results.

---

## Tech Stack & Standards
- **Model**: YOLO11n (Ultralytics)
- **Embeddings & Vector Search**: `facebook/dinov2-small` (PyTorch) + Qdrant (in-memory / local storage)
- **Export & Quantization**: ONNX, ONNX Runtime (`CPUExecutionProvider`), QDQ static calibration
- **Edge Simulation**: Docker (cgroups v2 CPU and memory limits)
- **Tracking & Versioning**: DVC (data artifacts), MLflow (experiment runs)
- **Tooling**: `uv`, `ruff`, `pytest`, `pandas`, `pyyaml`
