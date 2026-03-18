"""Train a two-tower model on MovieLens 25M and save artifacts for the demo."""

import logging
import os
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch

from two_tower.config import ModelConfig, TrainingConfig
from two_tower.dataset import (
    MovieLensDataset,
    build_genre_vectors,
    build_user_genre_profiles,
    load_movielens,
)
from two_tower.model import TwoTowerModel
from two_tower.retrieval import FAISSIndex
from two_tower.trainer import Trainer

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "data"
ARTIFACTS_DIR = Path(__file__).parent / "artifacts"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    logger.info("Loading MovieLens data...")
    ratings, movies = load_movielens(DATA_DIR, min_ratings=20)

    num_users = ratings["user_idx"].max() + 1  # type: ignore[operator]
    num_items = movies["item_idx"].max() + 1  # type: ignore[operator]
    logger.info(f"Users: {num_users}, Items: {num_items}, Interactions: {len(ratings)}")

    # Sample users for faster training (keep all their interactions)
    sample_fraction = 0.2
    logger.info(f"Sampling {sample_fraction:.0%} of users for faster training...")
    import polars as pl

    sampled_users = (
        ratings.select("user_idx")
        .unique()
        .sample(fraction=sample_fraction, seed=42)
    )
    ratings = ratings.join(sampled_users, on="user_idx")

    # Re-index after sampling
    unique_users = ratings.select("user_idx").unique().sort("user_idx").with_row_index("new_user_idx")
    unique_items = ratings.select("item_idx").unique().sort("item_idx").with_row_index("new_item_idx")
    ratings = ratings.join(unique_users, on="user_idx").join(unique_items, on="item_idx")
    ratings = ratings.drop("user_idx", "item_idx").rename({"new_user_idx": "user_idx", "new_item_idx": "item_idx"})
    movies = movies.join(unique_items, on="item_idx").drop("item_idx").rename({"new_item_idx": "item_idx"})

    num_users = ratings["user_idx"].max() + 1  # type: ignore[operator]
    num_items = movies["item_idx"].max() + 1  # type: ignore[operator]
    logger.info(f"After sampling — Users: {num_users}, Items: {num_items}, Interactions: {len(ratings)}")

    # Build feature tensors
    logger.info("Building genre vectors...")
    movie_genres = build_genre_vectors(movies.sort("item_idx")["genres"].to_list())

    logger.info("Normalizing years...")
    movie_years_raw = movies.sort("item_idx")["year"].to_list()
    min_year, max_year = min(movie_years_raw), max(movie_years_raw)
    movie_years = torch.tensor(
        [(y - min_year) / max(max_year - min_year, 1) for y in movie_years_raw],
        dtype=torch.float32,
    )

    logger.info("Building user genre profiles...")
    user_genre_profiles = build_user_genre_profiles(ratings, movie_genres, num_users)

    # Filter to positive interactions for contrastive learning
    positive_ratings = ratings.filter(ratings["rating"] >= 3.5)
    logger.info(f"Positive interactions: {len(positive_ratings)}")

    # Build dataset
    logger.info("Building PyTorch dataset...")
    dataset = MovieLensDataset(positive_ratings, user_genre_profiles, movie_genres, movie_years)

    # Configure and train
    model_config = ModelConfig(
        num_users=num_users,
        num_items=num_items,
        num_genres=20,
        embedding_dim=64,
        hidden_dims=[128, 64],
    )
    train_config = TrainingConfig(
        batch_size=2048,
        epochs=5,
        learning_rate=1e-3,
        device="mps" if torch.backends.mps.is_available() else "cpu",
    )
    logger.info(f"Device: {train_config.device}")

    model = TwoTowerModel(model_config)
    trainer = Trainer(model, train_config)
    logger.info("Starting training...")
    trainer.fit(dataset)

    # Build FAISS index
    logger.info("Building FAISS index...")
    model = model.cpu()
    index = FAISSIndex(model_config.embedding_dim)
    item_ids = torch.arange(num_items)
    index.build(model, item_ids, movie_genres, movie_years)

    # Save artifacts
    logger.info("Saving artifacts...")
    torch.save(model.state_dict(), ARTIFACTS_DIR / "model.pt")
    torch.save(model_config.model_dump(), ARTIFACTS_DIR / "model_config.json")
    torch.save(
        {
            "movie_genres": movie_genres,
            "movie_years": movie_years,
            "user_genre_profiles": user_genre_profiles,
            "num_users": num_users,
            "num_items": num_items,
        },
        ARTIFACTS_DIR / "features.pt",
    )

    movies.sort("item_idx").write_parquet(ARTIFACTS_DIR / "movies.parquet")
    ratings.write_parquet(ARTIFACTS_DIR / "ratings.parquet")

    import faiss as faiss_lib

    faiss_lib.write_index(index.index, str(ARTIFACTS_DIR / "faiss.index"))

    import numpy as np_save

    item_embeddings = index.get_item_embeddings()
    np_save.save(ARTIFACTS_DIR / "item_embeddings.npy", item_embeddings)

    logger.info(f"Done! Artifacts saved to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
