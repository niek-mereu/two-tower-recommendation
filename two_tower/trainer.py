import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from two_tower.config import TrainingConfig
from two_tower.dataset import MovieLensDataset
from two_tower.model import TwoTowerModel


class Trainer:
    """Training loop for the two-tower model with in-batch contrastive loss."""

    def __init__(self, model: TwoTowerModel, config: TrainingConfig):
        self.model = model.to(config.device)
        self.config = config
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        self.loss_fn = nn.CrossEntropyLoss()

    def fit(self, dataset: MovieLensDataset) -> list[dict[str, float]]:
        """Train the model. Returns per-epoch metrics."""
        val_size = int(len(dataset) * self.config.val_fraction)
        train_size = len(dataset) - val_size
        train_ds, val_ds = random_split(dataset, [train_size, val_size])

        train_loader = DataLoader(
            train_ds, batch_size=self.config.batch_size, shuffle=True, drop_last=True
        )
        val_loader = DataLoader(val_ds, batch_size=self.config.batch_size, drop_last=False)

        history: list[dict[str, float]] = []
        for epoch in range(self.config.epochs):
            train_loss = self._train_epoch(train_loader)
            val_loss, val_acc = self._eval_epoch(val_loader)
            metrics = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
            history.append(metrics)
            print(
                f"Epoch {epoch + 1}/{self.config.epochs} — "
                f"train_loss: {train_loss:.4f}, val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}",
                flush=True,
            )
        return history

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = len(loader)
        for i, batch in enumerate(loader):
            batch = {k: v.to(self.config.device) for k, v in batch.items()}
            logits = self.model(
                batch["user_id"],
                batch["user_genres"],
                batch["item_id"],
                batch["item_genres"],
                batch["item_year"],
            )
            # In-batch contrastive: diagonal is positive pair
            labels = torch.arange(logits.size(0), device=logits.device)
            loss = self.loss_fn(logits, labels)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            if (i + 1) % 50 == 0 or (i + 1) == n_batches:
                print(
                    f"  batch {i + 1}/{n_batches} — loss: {loss.item():.4f}",
                    flush=True,
                )
        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def _eval_epoch(self, loader: DataLoader) -> tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        for batch in loader:
            batch = {k: v.to(self.config.device) for k, v in batch.items()}
            logits = self.model(
                batch["user_id"],
                batch["user_genres"],
                batch["item_id"],
                batch["item_genres"],
                batch["item_year"],
            )
            labels = torch.arange(logits.size(0), device=logits.device)
            loss = self.loss_fn(logits, labels)
            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        n = max(len(loader), 1)
        return total_loss / n, correct / max(total, 1)
