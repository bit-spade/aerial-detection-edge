"""Pipeline runner for Data curation with DINOv2 and Qdrant.

Why this script exists:
Orchestrates embedding generation, vector indexing in local Qdrant, near-duplicate detection,
validation leakage analysis, rare-case scoring, and exports clean train lists
(full and deduped) with reproducible metadata saved to results/.
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from aerial_edge.curation.curate import (
    check_val_leakage,
    create_contact_sheet,
    find_near_duplicates,
    mine_rare_cases,
    plot_similarity_histogram,
)
from aerial_edge.curation.embed import extract_dinov2_embeddings
from aerial_edge.curation.index import build_or_load_index


def run_curation(config_path: Path) -> None:
    """Run full curation pipeline according to configuration."""
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    processed_dir = Path(
        config.get("dataset", {}).get("processed_dir", "data/processed/VisDrone2019-DET")
    )
    train_img_dir = processed_dir / "images" / "train"
    val_img_dir = processed_dir / "images" / "val"

    train_paths = sorted(train_img_dir.glob("*.jpg"))
    val_paths = sorted(val_img_dir.glob("*.jpg"))

    print(f"Found {len(train_paths)} train images and {len(val_paths)} val images.")
    curated_data_dir = Path("data/curated")
    curated_data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Embeddings extraction & caching
    cache_dir = Path(config["embedding"]["cache_dir"])
    train_cache = cache_dir / "train_dinov2.npz"
    val_cache = cache_dir / "val_dinov2.npz"

    print("Extracting/loading train DINOv2 embeddings...")
    train_embeds, train_files = extract_dinov2_embeddings(
        image_paths=train_paths,
        model_name=config["embedding"]["model_name"],
        batch_size=config["embedding"]["batch_size"],
        device_name=config["embedding"]["device"],
        cache_path=train_cache,
    )

    print("Extracting/loading val DINOv2 embeddings...")
    val_embeds, val_files = extract_dinov2_embeddings(
        image_paths=val_paths,
        model_name=config["embedding"]["model_name"],
        batch_size=config["embedding"]["batch_size"],
        device_name=config["embedding"]["device"],
        cache_path=val_cache,
    )

    # 2. Index in Qdrant Local Mode
    qdrant_cfg = config["qdrant"]
    print(f"Indexing train embeddings in local Qdrant ({qdrant_cfg['storage_path']})...")
    client = build_or_load_index(
        storage_path=Path(qdrant_cfg["storage_path"]),
        collection_name=qdrant_cfg["collection_name"],
        embeddings=train_embeds,
        filenames=train_files,
        recreate=True,
        distance=qdrant_cfg.get("distance", "Cosine"),
    )

    # 3. Near-duplicate removal in train split
    threshold = float(config["curation"]["similarity_threshold"])
    print(f"Identifying near-duplicates in train set (similarity >= {threshold})...")
    removed_dupes, nearest_sims, duplicate_pairs = find_near_duplicates(
        embeddings=train_embeds,
        filenames=train_files,
        similarity_threshold=threshold,
        client=client,
        collection_name=qdrant_cfg["collection_name"],
    )
    print(
        f"Identified {len(removed_dupes)} duplicate images to remove ({len(duplicate_pairs)} duplicate pairs)."
    )

    # Save histogram
    hist_path = Path("results/duplicates_histogram.png")
    plot_similarity_histogram(nearest_sims, threshold, hist_path)
    print(f"Saved similarity histogram to {hist_path}")

    # Save removed images list
    removed_df = pd.DataFrame(duplicate_pairs)
    removed_csv = Path("results/removed_duplicates.csv")
    removed_df.to_csv(removed_csv, index=False)
    print(f"Saved duplicate pairs to {removed_csv}")

    # 4. Data leakage check (Val -> Train)
    leakage_thresh = float(config["curation"]["leakage_threshold"])
    print(f"Checking validation set leakage against train set (threshold >= {leakage_thresh})...")
    leakage_pairs = check_val_leakage(
        train_embeddings=train_embeds,
        train_filenames=train_files,
        val_embeddings=val_embeds,
        val_filenames=val_files,
        similarity_threshold=leakage_thresh,
        client=client,
        collection_name=qdrant_cfg["collection_name"],
    )
    print(f"Found {len(leakage_pairs)} val images with near-duplicates in train set.")
    leakage_df = pd.DataFrame(leakage_pairs)
    leakage_csv = Path("results/val_leakage_pairs.csv")
    leakage_df.to_csv(leakage_csv, index=False)
    print(f"Saved leakage report to {leakage_csv}")

    # Remove leaked val images so they cannot contaminate evaluation metrics.
    # Keeping them in the val split would cause the model to be evaluated on images
    # it has effectively "seen" (near-duplicates exist in train), inflating reported mAP.
    leaked_val_names: set[str] = {pair["val_image"] for pair in leakage_pairs}
    clean_val_paths = [p for p in val_paths if p.name not in leaked_val_names]
    clean_val_list_path = curated_data_dir / "val_clean.txt"
    clean_val_list_path.write_text(
        "\n".join(str(p) for p in clean_val_paths) + "\n", encoding="utf-8"
    )
    if leaked_val_names:
        print(
            f"Removed {len(leaked_val_names)} leaked val images. "
            f"Clean val list ({len(clean_val_paths)} images) saved to {clean_val_list_path}"
        )
    else:
        print(f"No val leakage found — clean val list saved to {clean_val_list_path}.")

    # 5. Rare cases mining
    k = int(config["curation"]["outlier_k"])
    n_rarest = int(config["curation"]["n_rarest"])
    print(f"Mining {n_rarest} rarest images using mean k={k} nearest neighbor similarity...")
    rarest_df = mine_rare_cases(
        embeddings=train_embeds,
        filenames=train_files,
        k=k,
        n_rarest=n_rarest,
    )
    rarest_csv = Path("results/rarest_samples.csv")
    rarest_df.to_csv(rarest_csv, index=False)
    print(f"Saved rarest samples metadata to {rarest_csv}")

    # Contact sheet of 50 rarest images
    rarest_img_paths = [train_img_dir / fname for fname in rarest_df["filename"]]
    contact_sheet_path = Path("results/contact_sheet.jpg")
    create_contact_sheet(rarest_img_paths, contact_sheet_path)
    print(f"Saved 50 rarest contact sheet to {contact_sheet_path}")

    # 6. Save image lists for training (full and deduped)
    full_train_list = [str(train_img_dir / fname) for fname in train_files]
    deduped_set = set(train_files) - set(removed_dupes)
    deduped_train_list = [
        str(train_img_dir / fname) for fname in train_files if fname in deduped_set
    ]

    full_list_path = curated_data_dir / "train_full.txt"
    deduped_list_path = curated_data_dir / "train_deduped.txt"

    full_list_path.write_text("\n".join(full_train_list) + "\n", encoding="utf-8")
    deduped_list_path.write_text("\n".join(deduped_train_list) + "\n", encoding="utf-8")

    print(f"Saved full train list ({len(full_train_list)} images) to {full_list_path}")
    print(f"Saved deduped train list ({len(deduped_train_list)} images) to {deduped_list_path}")


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Run DINOv2 and Qdrant curation pipeline.")
    parser.add_argument(
        "--config", type=str, default="configs/curation.yaml", help="Path to curation config."
    )
    args = parser.parse_args()

    run_curation(Path(args.config))


if __name__ == "__main__":
    main()
