"""Training loop with AMP support, weighted loss, scheduler, and early stopping."""

from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import ExperimentConfig
from src.utils import ensure_dir, setup_logger


class Trainer:
    """Manages end-to-end training and validation of a PyTorch classification model."""

    def __init__(
        self,
        model: nn.Module,
        config: ExperimentConfig,
        device: torch.device,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.logger = setup_logger()
        self.use_amp = bool(config.use_amp and device.type == "cuda")

        weight_tensor = (
            class_weights.to(device)
            if (config.use_class_weights and class_weights is not None)
            else None
        )
        self.criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.epochs, eta_min=1e-6
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        ckpt_dir = ensure_dir(config.checkpoint_dir)
        self.best_checkpoint_path = ckpt_dir / f"{config.experiment_name}_best.pt"

    def fit(
        self, train_loader: DataLoader, val_loader: DataLoader
    ) -> Tuple[Dict[str, List[float]], Path, float]:
        """Train the model and return epoch history, best checkpoint path, and total seconds."""
        history: Dict[str, List[float]] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "val_f1_macro": [],
            "lr": [],
        }

        best_val_f1 = -1.0
        epochs_without_improvement = 0
        start_time = time.time()

        self.logger.info(
            "Starting training: %s | model=%s | dataset=%s | device=%s | amp=%s",
            self.config.experiment_name,
            self.config.model_name,
            self.config.dataset_name,
            self.device,
            self.use_amp,
        )

        for epoch in range(1, self.config.epochs + 1):
            epoch_start = time.time()
            train_loss, train_acc = self._train_one_epoch(train_loader, epoch)
            val_loss, val_acc, val_f1 = self._validate(val_loader)
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.scheduler.step()

            history["train_loss"].append(float(train_loss))
            history["train_acc"].append(float(train_acc))
            history["val_loss"].append(float(val_loss))
            history["val_acc"].append(float(val_acc))
            history["val_f1_macro"].append(float(val_f1))
            history["lr"].append(float(current_lr))

            elapsed = time.time() - epoch_start
            self.logger.info(
                "Epoch %02d/%02d (%.1fs) | train_loss=%.4f train_acc=%.4f | "
                "val_loss=%.4f val_acc=%.4f val_f1=%.4f | lr=%.2e",
                epoch,
                self.config.epochs,
                elapsed,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
                val_f1,
                current_lr,
            )

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                epochs_without_improvement = 0
                torch.save(self.model.state_dict(), self.best_checkpoint_path)
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.config.patience:
                    self.logger.info(
                        "Early stopping triggered at epoch %d (best val_f1=%.4f).",
                        epoch,
                        best_val_f1,
                    )
                    break

        total_seconds = time.time() - start_time
        self.logger.info(
            "Training finished in %.1f seconds. Best val_f1=%.4f",
            total_seconds,
            best_val_f1,
        )
        return history, self.best_checkpoint_path, total_seconds

    def _train_one_epoch(self, loader: DataLoader, epoch: int) -> Tuple[float, float]:
        self.model.train()
        running_loss = 0.0
        all_preds: List[int] = []
        all_targets: List[int] = []

        pbar = tqdm(loader, desc=f"Epoch {epoch:02d} [Train]", leave=False)
        for images, labels in pbar:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            preds = outputs.argmax(dim=1).detach().cpu().numpy()
            all_preds.extend(preds.tolist())
            all_targets.extend(labels.detach().cpu().numpy().tolist())
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        epoch_loss = running_loss / max(len(all_targets), 1)
        epoch_acc = accuracy_score(all_targets, all_preds)
        return epoch_loss, epoch_acc

    @torch.no_grad()
    def _validate(self, loader: DataLoader) -> Tuple[float, float, float]:
        self.model.eval()
        running_loss = 0.0
        all_preds: List[int] = []
        all_targets: List[int] = []

        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_targets.extend(labels.cpu().numpy().tolist())

        val_loss = running_loss / max(len(all_targets), 1)
        val_acc = accuracy_score(all_targets, all_preds)
        val_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
        return val_loss, val_acc, val_f1
