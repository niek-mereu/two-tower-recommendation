"""Fetch TMDB poster URLs for all movies in the demo artifacts.

Reads movieId -> tmdbId mapping from links.csv, then fetches poster paths
from the TMDB API. Saves results to demo/artifacts/posters.parquet.

Usage:
    uv run python demo/fetch_posters.py
"""

import asyncio
import logging
import os
from pathlib import Path

import aiohttp
import polars as pl
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "data" / "ml-25m"
ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w185"
MAX_CONCURRENT = 40
BATCH_LOG_INTERVAL = 500


async def fetch_poster(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    tmdb_id: int,
    api_key: str,
) -> str | None:
    """Fetch poster path for a single TMDB ID."""
    url = f"https://api.themoviedb.org/3/movie/{tmdb_id}"
    async with semaphore:
        try:
            async with session.get(url, params={"api_key": api_key}) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    return data.get("poster_path")
                if resp.status == 429:
                    retry_after = float(resp.headers.get("Retry-After", "2"))
                    await asyncio.sleep(retry_after)
                    return await fetch_poster(session, semaphore, tmdb_id, api_key)
                return None
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return None


async def fetch_all_posters(
    tmdb_ids: list[int], api_key: str
) -> dict[int, str | None]:
    """Fetch poster paths for all TMDB IDs in parallel batches."""
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    results: dict[int, str | None] = {}

    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for batch_start in range(0, len(tmdb_ids), BATCH_LOG_INTERVAL):
            batch = tmdb_ids[batch_start : batch_start + BATCH_LOG_INTERVAL]
            batch_results = await asyncio.gather(
                *(fetch_poster(session, semaphore, tmdb_id, api_key) for tmdb_id in batch)
            )
            for tmdb_id, poster_path in zip(batch, batch_results):
                results[tmdb_id] = poster_path

            found = sum(1 for v in results.values() if v is not None)
            logger.info(
                f"Progress: {min(batch_start + len(batch), len(tmdb_ids))}/{len(tmdb_ids)}"
                f" ({found} posters found)"
            )

    return results


def main() -> None:
    api_key = os.environ.get("TMDB_API_KEY")
    if not api_key:
        raise RuntimeError("TMDB_API_KEY not set. Add it to .env or export it.")

    # Load movie IDs from artifacts and TMDB links
    movies = pl.read_parquet(ARTIFACTS_DIR / "movies.parquet")
    links = pl.read_csv(DATA_DIR / "links.csv")

    # Join to get tmdbId for our movies
    movie_links = movies.join(links, on="movieId", how="left")
    # Drop rows without a tmdbId
    movie_links = movie_links.filter(pl.col("tmdbId").is_not_null())
    tmdb_ids = movie_links["tmdbId"].cast(pl.Int64).to_list()

    logger.info(f"Fetching posters for {len(tmdb_ids)} movies...")
    poster_map = asyncio.run(fetch_all_posters(tmdb_ids, api_key))

    # Build poster URL column
    poster_rows = []
    for row in movie_links.iter_rows(named=True):
        tmdb_id = int(row["tmdbId"])
        poster_path = poster_map.get(tmdb_id)
        poster_url = f"{TMDB_IMAGE_BASE}{poster_path}" if poster_path else None
        poster_rows.append({"item_idx": row["item_idx"], "poster_url": poster_url})

    posters_df = pl.DataFrame(poster_rows)
    found = posters_df.filter(pl.col("poster_url").is_not_null()).height
    logger.info(f"Found posters for {found}/{len(poster_rows)} movies")

    posters_df.write_parquet(ARTIFACTS_DIR / "posters.parquet")
    logger.info(f"Saved to {ARTIFACTS_DIR / 'posters.parquet'}")


if __name__ == "__main__":
    main()
