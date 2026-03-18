"""Streamlit demo for two-tower video recommendation.

Interactive grid where selecting a video updates your profile and re-ranks recommendations.
"""

from html import escape
from pathlib import Path

import numpy as np
import streamlit as st

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
COLS_PER_ROW = 4
NUM_RECS = 24


@st.cache_resource
def load_artifacts() -> tuple:
    """Load trained model and data artifacts."""
    import polars as pl
    import torch

    from two_tower.config import ModelConfig
    from two_tower.model import TwoTowerModel

    config_dict = torch.load(ARTIFACTS_DIR / "model_config.json", weights_only=False)
    config = ModelConfig(**config_dict)
    model = TwoTowerModel(config)
    model.load_state_dict(torch.load(ARTIFACTS_DIR / "model.pt", weights_only=True))
    model.eval()

    features = torch.load(ARTIFACTS_DIR / "features.pt", weights_only=False)

    item_embeddings = np.load(ARTIFACTS_DIR / "item_embeddings.npy")

    movies_df = pl.read_parquet(ARTIFACTS_DIR / "movies.parquet")

    poster_lookup: dict[int, str] = {}
    posters_path = ARTIFACTS_DIR / "posters.parquet"
    if posters_path.exists():
        posters_df = pl.read_parquet(posters_path)
        poster_lookup = {
            int(row["item_idx"]): row["poster_url"]
            for row in posters_df.iter_rows(named=True)
            if row["poster_url"] is not None
        }

    movie_lookup: dict[int, dict] = {
        int(row["item_idx"]): {
            "title": row["title"],
            "genres": row["genres"],
            "year": int(row["year"]),
            "poster_url": poster_lookup.get(int(row["item_idx"])),
        }
        for row in movies_df.iter_rows(named=True)
    }

    return model, item_embeddings, movie_lookup, features["user_genre_profiles"], features["movie_genres"]


MIN_EXPLORE_SLOTS = 4
EXPLORE_HALF_LIFE = 10  # watches until exploration halves


def get_recommendations(
    model: object,
    item_embeddings: np.ndarray,
    genre_profile: object,
    watched: set[int],
    movie_lookup: dict[int, dict],
) -> list[tuple[int, float]]:
    """Get recommendations with explore/exploit genre diversification.

    With few watches, recommendations are spread across many genres (explore).
    As watches increase, the top-scoring genre dominates (exploit), but at least
    MIN_EXPLORE_SLOTS slots are always reserved for other genres.
    """
    import torch
    from collections import defaultdict

    user_ids = torch.tensor([0], dtype=torch.long)
    user_genres = genre_profile.unsqueeze(0)

    with torch.no_grad():
        user_emb = model.encode_user(user_ids, user_genres).numpy().astype(np.float32)

    scores = (item_embeddings @ user_emb.T).squeeze(1)
    ranked_indices = np.argsort(-scores)

    # Build ranked candidates per primary genre
    genre_buckets: dict[str, list[tuple[int, float]]] = defaultdict(list)
    all_candidates: list[tuple[int, float]] = []
    for idx in ranked_indices:
        idx_int = int(idx)
        if idx_int in watched:
            continue
        info = movie_lookup.get(idx_int)
        if not info or info["genres"] == "(no genres listed)":
            continue
        primary_genre = info["genres"].split("|")[0]
        genre_buckets[primary_genre].append((idx_int, float(scores[idx])))
        all_candidates.append((idx_int, float(scores[idx])))
        if len(all_candidates) >= NUM_RECS * 10:
            break

    # Explore/exploit: decay exploration with number of watches
    # explore_ratio goes from 1.0 (all diverse) -> ~0.17 (MIN_EXPLORE_SLOTS/NUM_RECS)
    n_watched = len(watched)
    explore_ratio = max(
        MIN_EXPLORE_SLOTS / NUM_RECS,
        0.5 ** (n_watched / EXPLORE_HALF_LIFE),
    )
    n_explore = max(MIN_EXPLORE_SLOTS, int(NUM_RECS * explore_ratio))
    n_exploit = NUM_RECS - n_explore

    seen: set[int] = set()

    # Exploit slots: top items by pure score (any genre)
    exploit_results: list[tuple[int, float]] = []
    for item_idx, score in all_candidates:
        if item_idx not in seen:
            exploit_results.append((item_idx, score))
            seen.add(item_idx)
            if len(exploit_results) >= n_exploit:
                break

    # Explore slots: round-robin across genres not yet well-represented
    top_genre = None
    if exploit_results:
        top_info = movie_lookup.get(exploit_results[0][0])
        if top_info:
            top_genre = top_info["genres"].split("|")[0]

    # Sort genres: put the dominant genre last so explore favors other genres
    sorted_genres = sorted(genre_buckets, key=lambda g: (g == top_genre, -genre_buckets[g][0][1]))
    explore_results: list[tuple[int, float]] = []
    rr_idx = 0
    while len(explore_results) < n_explore:
        added_any = False
        for genre in sorted_genres:
            bucket = genre_buckets[genre]
            if rr_idx < len(bucket):
                item_idx, score = bucket[rr_idx]
                if item_idx not in seen:
                    explore_results.append((item_idx, score))
                    seen.add(item_idx)
                    added_any = True
                    if len(explore_results) >= n_explore:
                        break
        rr_idx += 1
        if not added_any:
            break

    # Merge: exploit first (top scores), then explore
    results = exploit_results + explore_results
    return results


def update_genre_profile(
    current_profile: object,
    movie_genres: object,
    item_idx: int,
    decay: float = 0.8,
) -> object:
    item_genre = movie_genres[item_idx].clone()
    item_norm = item_genre.sum()
    if item_norm > 0:
        item_genre /= item_norm
    updated = decay * current_profile + (1 - decay) * item_genre
    total = updated.sum()
    if total > 0:
        updated /= total
    return updated


COLS_PER_ROW = 6


def render_grid(
    recs: list[tuple[int, float]],
    movie_lookup: dict[int, dict],
    movie_genres: object,
) -> None:
    """Render clickable poster grid using native Streamlit widgets."""
    for row_start in range(0, len(recs), COLS_PER_ROW):
        row_recs = recs[row_start : row_start + COLS_PER_ROW]
        cols = st.columns(COLS_PER_ROW)
        for col, (item_idx, score) in zip(cols, row_recs):
            info = movie_lookup.get(item_idx)
            if not info:
                continue
            with col:
                poster_url = info.get("poster_url")
                if poster_url:
                    st.image(poster_url, use_container_width=True)
                else:
                    st.markdown(
                        '<div style="width:100%;aspect-ratio:2/3;background:#2a2a3e;'
                        'border-radius:6px;display:flex;align-items:center;justify-content:center;'
                        'color:#555;">No poster</div>',
                        unsafe_allow_html=True,
                    )
                title = info["title"]
                genres = info["genres"].replace("|", " / ")
                st.caption(f"**{title}**  \n{genres}  \n{info['year']} · {score:.3f}")
                if st.button("Watch", key=f"watch_{item_idx}"):
                    st.session_state.watched.append(item_idx)
                    st.session_state.genre_profile = update_genre_profile(
                        st.session_state.genre_profile, movie_genres, item_idx
                    )
                    st.rerun()


def main() -> None:
    st.set_page_config(page_title="Two-Tower Video Recommender", layout="wide")

    if not (ARTIFACTS_DIR / "model.pt").exists():
        st.error("No trained model found. Run `uv run python demo/train_demo.py` first.")
        return

    model, item_embeddings, movie_lookup, user_genre_profiles, movie_genres = load_artifacts()

    # Init session
    if "watched" not in st.session_state:
        st.session_state.watched = []
    if "genre_profile" not in st.session_state:
        uid = int(np.random.randint(0, user_genre_profiles.shape[0]))
        st.session_state.genre_profile = user_genre_profiles[uid].clone()

    st.sidebar.title("Your Profile")

    if st.sidebar.button("Reset"):
        uid = int(np.random.randint(0, user_genre_profiles.shape[0]))
        st.session_state.watched = []
        st.session_state.genre_profile = user_genre_profiles[uid].clone()
        st.rerun()

    st.sidebar.markdown(f"**Watched:** {len(st.session_state.watched)}")

    # Genre profile as simple text bars
    profile = st.session_state.genre_profile.numpy()
    from two_tower.dataset import ALL_GENRES

    top_genres = sorted(
        [(g, float(profile[i])) for i, g in enumerate(ALL_GENRES) if profile[i] > 0.01],
        key=lambda x: -x[1],
    )
    if top_genres:
        max_w = top_genres[0][1]
        bars = "".join(
            f'<div style="display:flex;align-items:center;margin:2px 0;font-size:0.8em;">'
            f'<span style="width:100px;text-align:right;padding-right:8px;color:#ccc;">{g}</span>'
            f'<div style="background:#4a9eff;height:14px;width:{w / max_w * 150:.0f}px;border-radius:3px;"></div>'
            f'<span style="padding-left:4px;color:#888;font-size:0.85em;">{w:.2f}</span>'
            f"</div>"
            for g, w in top_genres
        )
        st.sidebar.markdown(bars, unsafe_allow_html=True)

    # Watch history
    if st.session_state.watched:
        st.sidebar.markdown("**Recently watched:**")
        history_items = []
        for idx in reversed(st.session_state.watched[-10:]):
            info = movie_lookup.get(idx)
            if info:
                history_items.append(f"- {info['title']}")
        st.sidebar.markdown("\n".join(history_items))

    # --- Main content ---
    st.title("Recommended Videos")
    st.caption("Select a video below to watch it. Recommendations re-rank after each watch.")

    watched_set = set(st.session_state.watched)
    recs = get_recommendations(
        model, item_embeddings, st.session_state.genre_profile, watched_set, movie_lookup
    )

    render_grid(recs, movie_lookup, movie_genres)


if __name__ == "__main__":
    main()
