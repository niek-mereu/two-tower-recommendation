from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    """Configuration for the two-tower model."""

    embedding_dim: int = 64
    user_feature_dim: int = 32
    item_feature_dim: int = 32
    hidden_dims: list[int] = Field(default_factory=lambda: [128, 64])
    dropout: float = 0.1
    num_users: int = 1
    num_items: int = 1
    num_genres: int = 20
    temperature: float = 0.05


class TrainingConfig(BaseModel):
    """Configuration for training."""

    batch_size: int = 1024
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 10
    val_fraction: float = 0.1
    device: str = "cpu"
