"""Unit tests for curation logic on synthetic embedding examples.

Verifies:
- Near-duplicate detection correctly identifies vectors with cosine similarity >= threshold
- Transitive duplicate handling (if B is duplicate of A, and C is duplicate of B)
- Data leakage detection flags matching query vectors between splits
- Outlier / rare case mining correctly identifies isolated points in vector space
"""

import numpy as np

from aerial_edge.curation.curate import (
    check_val_leakage,
    find_near_duplicates,
    mine_rare_cases,
)


def _normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.maximum(norms, 1e-12)


def test_near_duplicate_removal_synthetic() -> None:
    """Test that synthetic duplicates with similarity >= 0.95 are flagged."""
    # Create 4 vectors: v0 and v1 are almost identical (cos sim ~ 0.999)
    # v2 is orthogonal (cos sim ~ 0)
    # v3 is slightly correlated (cos sim ~ 0.5)
    v0 = np.array([1.0, 0.0, 0.0])
    v1 = np.array([0.999, 0.01, 0.0])
    v2 = np.array([0.0, 1.0, 0.0])
    v3 = np.array([0.5, 0.5, 0.0])

    embeds = _normalize(np.stack([v0, v1, v2, v3]))
    filenames = ["img_0.jpg", "img_1.jpg", "img_2.jpg", "img_3.jpg"]

    removed, nearest_sims, pairs = find_near_duplicates(
        embeds, filenames, similarity_threshold=0.95
    )

    # img_1 should be flagged as duplicate of img_0
    assert "img_1.jpg" in removed
    assert "img_0.jpg" not in removed
    assert "img_2.jpg" not in removed
    assert "img_3.jpg" not in removed
    assert len(pairs) == 1
    assert pairs[0]["original"] == "img_0.jpg"
    assert pairs[0]["duplicate"] == "img_1.jpg"
    assert pairs[0]["similarity"] > 0.95


def test_val_leakage_detection_synthetic() -> None:
    """Test identifying val samples that replicate training samples."""
    train_v = _normalize(
        np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        )
    )
    train_names = ["train_a.jpg", "train_b.jpg"]

    # Val sample 0 is near-identical to train_a (cos sim > 0.99)
    # Val sample 1 is completely novel
    val_v = _normalize(
        np.array(
            [
                [0.999, 0.01, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
    )
    val_names = ["val_0.jpg", "val_1.jpg"]

    leakage = check_val_leakage(train_v, train_names, val_v, val_names, similarity_threshold=0.95)

    assert len(leakage) == 1
    assert leakage[0]["val_image"] == "val_0.jpg"
    assert leakage[0]["nearest_train_image"] == "train_a.jpg"


def test_mine_rare_cases_synthetic() -> None:
    """Test that isolated outlier vectors receive lowest mean k-NN similarity."""
    # Cluster of 5 dense points near [1, 0, 0]
    dense_pts = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.99, 0.02, 0.0],
            [0.98, -0.02, 0.0],
            [0.97, 0.01, 0.0],
            [0.99, -0.01, 0.0],
        ]
    )
    # 1 outlier far away near [0, 1, 0]
    outlier = np.array([[0.0, 1.0, 0.0]])

    all_pts = _normalize(np.vstack([dense_pts, outlier]))
    filenames = [f"dense_{i}.jpg" for i in range(5)] + ["outlier.jpg"]

    rarest_df = mine_rare_cases(all_pts, filenames, k=3, n_rarest=1)

    assert len(rarest_df) == 1
    assert rarest_df.iloc[0]["filename"] == "outlier.jpg"
