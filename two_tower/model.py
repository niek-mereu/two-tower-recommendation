import torch
import torch.nn as nn
import torch.nn.functional as F

from two_tower.config import ModelConfig


class Tower(nn.Module):
    """Generic tower (MLP) that maps input features to an embedding."""

    def __init__(self, input_dim: int, hidden_dims: list[int], output_dim: int, dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev_dim, h), nn.ReLU(), nn.BatchNorm1d(h), nn.Dropout(dropout)])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class TwoTowerModel(nn.Module):
    """Two-tower (dual encoder) model for recommendation.

    User tower and item tower produce embeddings in the same space.
    Similarity is measured via dot product (scaled by temperature).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # User embeddings + feature projection
        self.user_embedding = nn.Embedding(config.num_users, config.user_feature_dim)
        self.user_genre_proj = nn.Linear(config.num_genres, config.user_feature_dim)
        user_input_dim = config.user_feature_dim * 2  # id embed + genre prefs

        # Item embeddings + feature projection
        self.item_embedding = nn.Embedding(config.num_items, config.item_feature_dim)
        self.item_genre_proj = nn.Linear(config.num_genres, config.item_feature_dim)
        self.item_year_proj = nn.Linear(1, config.item_feature_dim)
        item_input_dim = config.item_feature_dim * 3  # id embed + genre + year

        self.user_tower = Tower(user_input_dim, config.hidden_dims, config.embedding_dim, config.dropout)
        self.item_tower = Tower(item_input_dim, config.hidden_dims, config.embedding_dim, config.dropout)
        self.temperature = config.temperature

    def encode_user(self, user_ids: torch.Tensor, user_genres: torch.Tensor) -> torch.Tensor:
        """Encode users into embedding space."""
        uid_emb = self.user_embedding(user_ids)
        genre_emb = self.user_genre_proj(user_genres)
        return self.user_tower(torch.cat([uid_emb, genre_emb], dim=-1))

    def encode_item(
        self, item_ids: torch.Tensor, item_genres: torch.Tensor, item_years: torch.Tensor
    ) -> torch.Tensor:
        """Encode items into embedding space."""
        iid_emb = self.item_embedding(item_ids)
        genre_emb = self.item_genre_proj(item_genres)
        year_emb = self.item_year_proj(item_years.unsqueeze(-1))
        return self.item_tower(torch.cat([iid_emb, genre_emb, year_emb], dim=-1))

    def forward(
        self,
        user_ids: torch.Tensor,
        user_genres: torch.Tensor,
        item_ids: torch.Tensor,
        item_genres: torch.Tensor,
        item_years: torch.Tensor,
    ) -> torch.Tensor:
        """Compute similarity matrix (in-batch) for contrastive loss."""
        user_emb = self.encode_user(user_ids, user_genres)
        item_emb = self.encode_item(item_ids, item_genres, item_years)
        # Scaled cosine similarity matrix [batch, batch]
        return torch.matmul(user_emb, item_emb.T) / self.temperature
