import zipfile
from pathlib import Path

import polars as pl
import requests
import torch
from torch.utils.data import Dataset

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
ALL_GENRES = [
    "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "IMAX",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
    "(no genres listed)",
]
GENRE_TO_IDX = {g: i for i, g in enumerate(ALL_GENRES)}


def download_movielens(data_dir: Path) -> Path:
    """Download and extract MovieLens 25M if not already present."""
    extract_dir = data_dir / "ml-25m"
    if extract_dir.exists():
        return extract_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "ml-25m.zip"

    if not zip_path.exists():
        print("Downloading MovieLens 25M (~250MB)...")
        resp = requests.get(MOVIELENS_URL, stream=True, timeout=300)
        resp.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        print("Download complete.")

    print("Extracting...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_dir)
    print("Extraction complete.")
    return extract_dir


def load_movielens(data_dir: Path, min_ratings: int = 5) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load and preprocess MovieLens data.

    Returns (interactions, movies) DataFrames.
    """
    ml_dir = download_movielens(data_dir)

    ratings = pl.read_csv(ml_dir / "ratings.csv")
    movies = pl.read_csv(ml_dir / "movies.csv")

    # Filter users with at least min_ratings
    user_counts = ratings.group_by("userId").len()
    active_users = user_counts.filter(pl.col("len") >= min_ratings).select("userId")
    ratings = ratings.join(active_users, on="userId")

    # Reindex user and movie IDs to contiguous range
    unique_users = ratings.select("userId").unique().sort("userId").with_row_index("user_idx")
    unique_movies = ratings.select("movieId").unique().sort("movieId").with_row_index("item_idx")

    ratings = ratings.join(unique_users, on="userId").join(unique_movies, on="movieId")

    # Parse genres into multi-hot
    movies = movies.join(unique_movies, on="movieId")

    # Extract year from title
    movies = movies.with_columns(
        pl.col("title")
        .str.extract(r"\((\d{4})\)\s*$", 1)
        .cast(pl.Int32, strict=False)
        .fill_null(2000)
        .alias("year")
    )

    return ratings, movies


def build_genre_vectors(genres_str: list[str]) -> torch.Tensor:
    """Convert list of pipe-separated genre strings to multi-hot tensor."""
    vectors = torch.zeros(len(genres_str), len(ALL_GENRES))
    for i, gs in enumerate(genres_str):
        for g in gs.split("|"):
            if g in GENRE_TO_IDX:
                vectors[i, GENRE_TO_IDX[g]] = 1.0
    return vectors


def build_user_genre_profiles(
    ratings: pl.DataFrame, movie_genres: torch.Tensor, num_users: int
) -> torch.Tensor:
    """Build user genre preference vectors from their rating history."""
    positive = ratings.filter(pl.col("rating") >= 3.5)
    user_idx = torch.tensor(positive["user_idx"].to_list(), dtype=torch.long)
    item_idx = torch.tensor(positive["item_idx"].to_list(), dtype=torch.long)
    # Scatter-add item genres into user profiles
    profiles = torch.zeros(num_users, len(ALL_GENRES))
    profiles.index_add_(0, user_idx, movie_genres[item_idx])
    # L1 normalize
    norms = profiles.sum(dim=-1, keepdim=True).clamp(min=1.0)
    return profiles / norms


class MovieLensDataset(Dataset):
    """PyTorch dataset for MovieLens two-tower training."""

    def __init__(
        self,
        ratings: pl.DataFrame,
        user_genre_profiles: torch.Tensor,
        movie_genres: torch.Tensor,
        movie_years: torch.Tensor,
    ):
        self.user_ids = torch.tensor(ratings["user_idx"].to_list(), dtype=torch.long)
        self.item_ids = torch.tensor(ratings["item_idx"].to_list(), dtype=torch.long)
        self.ratings = torch.tensor(ratings["rating"].to_list(), dtype=torch.float32)
        self.user_genre_profiles = user_genre_profiles
        self.movie_genres = movie_genres
        self.movie_years = movie_years

    def __len__(self) -> int:
        return len(self.user_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        uid = self.user_ids[idx]
        iid = self.item_ids[idx]
        return {
            "user_id": uid,
            "user_genres": self.user_genre_profiles[uid],
            "item_id": iid,
            "item_genres": self.movie_genres[iid],
            "item_year": self.movie_years[iid],
            "rating": self.ratings[idx],
        }
