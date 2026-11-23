"""Dataset curation algorithms: deduplication, data leakage detection, and rare case mining.

Why this module exists:
Aerial datasets often contain video sequences where consecutive drone frames are virtually identical.
Near-duplicates in training cause overfitting, while leakage between train and val splits
artificially inflates evaluation metrics. Mining low-density embeddings identifies rare/underrepresented
scenarios (e.g., unusual lighting, rare vehicle configurations) essential for robust edge deployment.
"""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def find_near_duplicates(
    embeddings: np.ndarray,
    filenames: list[str],
    similarity_threshold: float = 0.95,
) -> tuple[list[str], list[float], list[dict[str, Any]]]:
    """Identify near-duplicate images within the training split.

    Uses cosine similarity (dot product on normalized embeddings).
    For each image i, finds images j > i with similarity >= threshold.
    Returns:
        removed_filenames: unique set of duplicate images to drop.
        nearest_sims: maximum similarity to any OTHER image for each sample (for histogram).
        duplicate_pairs: list of pair metadata dicts.
    """
    n = len(filenames)
    if n <= 1:
        return [], [], []

    # Compute similarity matrix in blocks to manage memory
    # Cosine similarity between normalized vectors = dot product
    removed_set: set[str] = set()
    nearest_sims: list[float] = []
    duplicate_pairs: list[dict[str, Any]] = []

    block_size = 500
    for i in range(0, n, block_size):
        end_i = min(i + block_size, n)
        sim_block = np.dot(embeddings[i:end_i], embeddings.T)  # (block_size, n)

        for local_idx in range(end_i - i):
            global_i = i + local_idx
            # Exclude self-similarity
            row = sim_block[local_idx].copy()
            row[global_i] = -1.0
            max_sim = float(np.max(row))
            nearest_sims.append(max_sim)

            # Check duplicates with higher indices (j > global_i)
            # If global_i is already marked for removal, skip propagating from it
            if filenames[global_i] in removed_set:
                continue

            for global_j in range(global_i + 1, n):
                sim = float(sim_block[local_idx, global_j])
                if sim >= similarity_threshold:
                    dup_name = filenames[global_j]
                    if dup_name not in removed_set:
                        removed_set.add(dup_name)
                        duplicate_pairs.append(
                            {
                                "original": filenames[global_i],
                                "duplicate": dup_name,
                                "similarity": round(sim, 4),
                            }
                        )

    return sorted(removed_set), nearest_sims, duplicate_pairs


def check_val_leakage(
    train_embeddings: np.ndarray,
    train_filenames: list[str],
    val_embeddings: np.ndarray,
    val_filenames: list[str],
    similarity_threshold: float = 0.95,
) -> list[dict[str, Any]]:
    """Check for train-val contamination by finding val images with near-duplicates in train."""
    leakage_pairs: list[dict[str, Any]] = []
    # Dot product between val and train: (N_val, N_train)
    sim_matrix = np.dot(val_embeddings, train_embeddings.T)

    for val_idx, val_name in enumerate(val_filenames):
        row = sim_matrix[val_idx]
        best_train_idx = int(np.argmax(row))
        best_sim = float(row[best_train_idx])

        if best_sim >= similarity_threshold:
            leakage_pairs.append(
                {
                    "val_image": val_name,
                    "nearest_train_image": train_filenames[best_train_idx],
                    "similarity": round(best_sim, 4),
                }
            )

    return leakage_pairs


def mine_rare_cases(
    embeddings: np.ndarray,
    filenames: list[str],
    k: int = 10,
    n_rarest: int = 50,
) -> pd.DataFrame:
    """Score each image by mean similarity to its k nearest neighbors (local density).

    Lowest mean similarity indicates isolated, rare, or outlier samples.
    """
    n = len(filenames)
    k_eff = min(k, max(1, n - 1))
    mean_sims: list[float] = []

    block_size = 500
    for i in range(0, n, block_size):
        end_i = min(i + block_size, n)
        sim_block = np.dot(embeddings[i:end_i], embeddings.T)

        for local_idx in range(end_i - i):
            global_i = i + local_idx
            row = sim_block[local_idx].copy()
            row[global_i] = -1.0  # exclude self
            # Top-k largest similarities
            top_k_sims = np.partition(row, -k_eff)[-k_eff:]
            mean_sims.append(float(np.mean(top_k_sims)))

    df = pd.DataFrame(
        {
            "filename": filenames,
            "mean_knn_similarity": mean_sims,
        }
    )
    # Sort ascending: lowest similarity = rarest
    rarest_df = df.sort_values("mean_knn_similarity").head(n_rarest).reset_index(drop=True)
    return rarest_df


def plot_similarity_histogram(similarities: list[float], threshold: float, save_path: Path) -> None:
    """Plot distribution of nearest-neighbor similarities with threshold vertical line."""
    plt.figure(figsize=(8, 5))
    plt.hist(similarities, bins=50, color="#1f77b4", edgecolor="black", alpha=0.7)
    plt.axvline(
        threshold, color="red", linestyle="--", linewidth=2, label=f"Threshold ({threshold})"
    )
    plt.title("Distribution of Nearest-Neighbor Cosine Similarities (Train Split)")
    plt.xlabel("Cosine Similarity")
    plt.ylabel("Number of Samples")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200)
    plt.close()


def create_contact_sheet(
    image_paths: list[Path],
    save_path: Path,
    ncols: int = 10,
    thumb_size: tuple[int, int] = (150, 150),
) -> None:
    """Generate a clean contact sheet image of rare samples for inspection."""
    if not image_paths:
        return

    n_images = len(image_paths)
    nrows = (n_images + ncols - 1) // ncols
    sheet = Image.new("RGB", (ncols * thumb_size[0], nrows * thumb_size[1]), color="black")

    for idx, path in enumerate(image_paths):
        r = idx // ncols
        c = idx % ncols
        try:
            with Image.open(path) as img:
                img_thumb = img.convert("RGB")
                img_thumb.thumbnail(thumb_size)
                # Center thumbnail in cell
                offset_x = c * thumb_size[0] + (thumb_size[0] - img_thumb.width) // 2
                offset_y = r * thumb_size[1] + (thumb_size[1] - img_thumb.height) // 2
                sheet.paste(img_thumb, (offset_x, offset_y))
        except Exception as e:
            print(f"Warning: could not load thumbnail for {path}: {e}")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(save_path, quality=90)
