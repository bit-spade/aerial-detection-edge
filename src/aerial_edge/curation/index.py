"""Qdrant local vector database indexing and search utilities.

Why this module exists:
Qdrant embedded local mode (QdrantClient(path=...)) allows fast in-process vector indexing
and cosine similarity retrieval without spinning up a separate Docker daemon or external service.
This simplifies local experimentation, deduplication, and anomaly mining.
"""

from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


def build_or_load_index(
    storage_path: Path,
    collection_name: str,
    embeddings: np.ndarray,
    filenames: list[str],
    recreate: bool = False,
    distance: str = "Cosine",
) -> QdrantClient:
    """Build or open a local Qdrant collection indexed with the configured distance metric.

    Args:
        storage_path: Directory path for Qdrant SQLite/storage files.
        collection_name: Name of the collection.
        embeddings: Array of shape (N, dim), normalized.
        filenames: List of image filenames (stored in payload).
        recreate: Whether to overwrite existing collection.
        distance: Distance metric name as a string (e.g. "Cosine", "Dot", "Euclid").
                  Resolved to a qdrant_client Distance enum at call time so the
                  configured value from curation.yaml is actually respected.
    """
    distance_enum = Distance[distance.upper()]
    storage_path.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(storage_path))

    exists = client.collection_exists(collection_name=collection_name)
    if exists and not recreate:
        return client

    if exists and recreate:
        client.delete_collection(collection_name=collection_name)

    dim = embeddings.shape[1]
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=dim, distance=distance_enum),
    )

    batch_size = 256
    total = len(filenames)
    for i in range(0, total, batch_size):
        end = min(i + batch_size, total)
        points = [
            PointStruct(
                id=idx,
                vector=embeddings[idx].tolist(),
                payload={"filename": filenames[idx]},
            )
            for idx in range(i, end)
        ]
        client.upsert(collection_name=collection_name, points=points)

    return client


def search_nearest(
    client: QdrantClient,
    collection_name: str,
    query_vector: np.ndarray | list[float],
    limit: int = 10,
    score_threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Query Qdrant collection for nearest neighbors."""
    vec = query_vector.tolist() if isinstance(query_vector, np.ndarray) else query_vector
    results = client.query_points(
        collection_name=collection_name,
        query=vec,
        limit=limit,
        score_threshold=score_threshold,
    ).points

    return [
        {
            "id": r.id,
            "score": float(r.score),
            "filename": r.payload["filename"],
        }
        for r in results
    ]
