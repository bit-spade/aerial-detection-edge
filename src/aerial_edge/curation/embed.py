"""DINOv2 embedding extraction for aerial imagery.

Why this module exists:
Self-supervised vision foundation models like DINOv2 capture rich semantic and spatial features
without class-label supervision. By extracting DINOv2 embeddings (facebook/dinov2-small, 384-d)
and normalizing them to unit length, cosine similarity directly corresponds to inner products.
This enables efficient vector search, duplicate detection, and outlier mining.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModel


class ImageListDataset(Dataset):
    """PyTorch Dataset loading RGB images for embedding extraction."""

    def __init__(self, image_paths: list[Path], transform: transforms.Compose) -> None:
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        path = self.image_paths[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
            return self.transform(img)


def get_optimal_device(requested_device: str = "mps") -> torch.device:
    """Return requested PyTorch device (e.g. mps) with automatic cpu fallback."""
    if requested_device == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if requested_device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _compute_cache_key(image_paths: list[Path], model_name: str) -> str:
    """Compute a stable fingerprint for a set of images + model name.

    Why this function exists:
    A cache hit is only valid when the same images (same paths and mtimes) were embedded
    with the same model. Without this check, adding/removing images or upgrading the model
    silently returns stale vectors, corrupting deduplication and leakage results.
    The key is a SHA-256 digest of sorted (path, mtime) pairs and the model name.
    """
    entries = sorted((str(p), p.stat().st_mtime) for p in image_paths)
    payload = json.dumps({"model": model_name, "files": entries}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def extract_dinov2_embeddings(
    image_paths: list[Path],
    model_name: str = "facebook/dinov2-small",
    batch_size: int = 32,
    device_name: str = "mps",
    cache_path: Path | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Extract L2-normalized DINOv2 embeddings for a list of images.

    If cache_path exists and its fingerprint matches the current images + model,
    loads directly from disk. Otherwise re-extracts and overwrites the cache.
    Returns:
        embeddings: np.ndarray of shape (N, 384), float32, unit-norm.
        filenames: list of image filenames corresponding to each row.
    """
    if cache_path and cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        stored_key = str(data.get("cache_key", "")) if "cache_key" in data else ""
        current_key = _compute_cache_key(image_paths, model_name)
        if stored_key == current_key:
            return data["embeddings"], data["filenames"].tolist()
        # Cache is stale (images changed, model changed, or paths changed) — re-extract.
        print(f"Cache at {cache_path} is stale (fingerprint mismatch). Re-extracting embeddings.")

    device = get_optimal_device(device_name)
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    # Build image transformation matching DINOv2 pre-processing
    # Default processor size is typically (224, 224)
    size = processor.size.get("height", 224)
    transform = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
        ]
    )

    dataset = ImageListDataset(image_paths, transform=transform)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type != "cpu"),
    )

    all_embeddings: list[np.ndarray] = []
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)
            outputs = model(pixel_values=batch)
            # Use pooler_output if available, else CLS token at index 0
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                features = outputs.pooler_output
            else:
                features = outputs.last_hidden_state[:, 0, :]

            # L2 normalize so cosine similarity equals dot product
            features = torch.nn.functional.normalize(features, p=2, dim=1)
            all_embeddings.append(features.cpu().numpy().astype(np.float32))

    embeddings = (
        np.concatenate(all_embeddings, axis=0)
        if all_embeddings
        else np.empty((0, 384), dtype=np.float32)
    )
    filenames = [p.name for p in image_paths]

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_key = _compute_cache_key(image_paths, model_name)
        np.savez_compressed(
            cache_path,
            embeddings=embeddings,
            filenames=np.array(filenames),
            cache_key=np.array(cache_key),
        )

    return embeddings, filenames
