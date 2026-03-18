import faiss
import numpy as np
import torch

from two_tower.model import TwoTowerModel


class FAISSIndex:
    """FAISS-based approximate nearest neighbor index for item retrieval."""

    def __init__(self, embedding_dim: int):
        self.index = faiss.IndexFlatIP(embedding_dim)
        self.item_ids: np.ndarray | None = None

    def build(
        self,
        model: TwoTowerModel,
        item_ids: torch.Tensor,
        item_genres: torch.Tensor,
        item_years: torch.Tensor,
        batch_size: int = 4096,
    ) -> None:
        """Build the index from all items."""
        model.eval()
        all_embeddings: list[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, len(item_ids), batch_size):
                end = start + batch_size
                emb = model.encode_item(
                    item_ids[start:end],
                    item_genres[start:end],
                    item_years[start:end],
                )
                all_embeddings.append(emb.cpu().numpy())

        embeddings = np.vstack(all_embeddings).astype(np.float32)
        self.index.reset()
        self.index.add(embeddings)
        self.item_ids = item_ids.cpu().numpy()

    def query(
        self,
        model: TwoTowerModel,
        user_ids: torch.Tensor,
        user_genres: torch.Tensor,
        top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Retrieve top-K items for given users.

        Returns (item_indices, scores) each of shape [num_users, top_k].
        """
        model.eval()
        with torch.no_grad():
            user_emb = model.encode_user(user_ids, user_genres).cpu().numpy().astype(np.float32)

        scores, indices = self.index.search(user_emb, top_k)
        return indices, scores

    def get_item_embeddings(self) -> np.ndarray:
        """Return all item embeddings from the index."""
        return faiss.rev_swig_ptr(self.index.get_xb(), self.index.ntotal * self.index.d).reshape(
            self.index.ntotal, self.index.d
        )
