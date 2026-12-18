"""Pipeline d'entraînement : Adam, scheduler, early stopping, checkpoint du meilleur modèle,
suivi des pertes/métriques et support GPU (précision mixte automatique).

Utilisation (depuis la racine du projet) :
    python -m training.train --epochs 50
ou dans un notebook :
    from training.train import main; main(epochs=50)
"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import config as cfg
from models.unet import UNet, save_checkpoint, count_parameters
from training.losses import SegmentationLoss
from utils.metrics import confusion_counts, metrics_from_counts


def set_seed(seed: int = cfg.SEED):
    """Fixe les graines pour la reproductibilité."""
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class EarlyStopping:
    """Arrête l'entraînement si le score de validation ne s'améliore plus."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.counter, self.stop = -float("inf"), 0, False

    def step(self, score: float) -> bool:
        """Retourne True si le score s'est amélioré."""
        if score > self.best + self.min_delta:
            self.best, self.counter = score, 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.stop = True
        return False


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp, grad_clip):
    model.train()
    total, n = 0.0, 0
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
        loss = criterion(logits.float(), masks)       # perte calculée en float32
        if not torch.isfinite(loss):
            raise RuntimeError("Perte non finie (NaN/Inf) : réduisez le learning rate "
                               "ou vérifiez les données.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * images.size(0)
        n += images.size(0)
    if n == 0:
        raise RuntimeError("Le DataLoader d'entraînement est vide.")
    return total / n


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device, use_amp=False, threshold=0.5):
    """Perte moyenne + métriques globales (cumul des TP/FP/FN/TN sur tout le loader)."""
    model.eval()
    total, n = 0.0, 0
    counts = torch.zeros(4, dtype=torch.long, device=device)
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
        logits = logits.float()
        total += criterion(logits, masks).item() * images.size(0)
        n += images.size(0)
        counts += confusion_counts(logits, masks, threshold)
    out = metrics_from_counts(counts.tolist())
    out["loss"] = total / max(n, 1)
    return out


def run_training(model, train_loader, val_loader, device=None,
                 epochs=None, lr=None, weight_decay=1e-5, patience=None,
                 sched_patience=None, grad_clip=1.0, use_amp=None,
                 ckpt_path=None, history_path=None):
    """Boucle complète. Le meilleur modèle (Dice de validation maximal) est sauvegardé
    automatiquement ; l'historique est écrit après CHAQUE époque (utile si la session
    Kaggle/Colab s'interrompt)."""
    epochs = epochs or cfg.EPOCHS
    lr = lr or cfg.LEARNING_RATE
    patience = patience or cfg.PATIENCE
    sched_patience = sched_patience or cfg.SCHEDULER_PATIENCE
    ckpt_path = Path(ckpt_path or cfg.BEST_MODEL_PATH)
    history_path = Path(history_path or cfg.HISTORY_CSV)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") if use_amp is None else (use_amp and device.type == "cuda")
    model = model.to(device)

    criterion = SegmentationLoss(cfg.NUM_CLASSES, cfg.BCE_WEIGHT, cfg.DICE_WEIGHT)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # Le LR est divisé par 2 si le Dice de validation stagne
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=sched_patience)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    stopper = EarlyStopping(patience=patience)

    print(f"Périphérique : {device} | AMP : {use_amp} | "
          f"Paramètres : {count_parameters(model):,}")
    history = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer,
                                     scaler, device, use_amp, grad_clip)
        val = evaluate_loader(model, val_loader, criterion, device, use_amp)
        scheduler.step(val["dice"])
        current_lr = optimizer.param_groups[0]["lr"]

        improved = stopper.step(val["dice"])
        if improved:
            save_checkpoint(model, ckpt_path, extra={
                "epoch": epoch, "val_dice": val["dice"], "val_iou": val["iou"],
                "val_loss": val["loss"]})

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val["loss"],
                        "val_dice": val["dice"], "val_iou": val["iou"],
                        "val_precision": val["precision"], "val_recall": val["recall"],
                        "val_accuracy": val["accuracy"], "lr": current_lr})
        pd.DataFrame(history).to_csv(history_path, index=False)

        print(f"Époque {epoch:03d}/{epochs} | train_loss {train_loss:.4f} | "
              f"val_loss {val['loss']:.4f} | val_dice {val['dice']:.4f} | "
              f"val_iou {val['iou']:.4f} | lr {current_lr:.2e} | {time.time() - t0:.0f}s"
              + ("  <- meilleur modèle sauvegardé" if improved else ""))

        if stopper.stop:
            print(f"Early stopping : pas d'amélioration depuis {patience} époques.")
            break

    print(f"Meilleur Dice de validation : {stopper.best:.4f} | modèle : {ckpt_path}")
    return pd.DataFrame(history)


def main(epochs=None, lr=None, patience=None, base_filters=64, batch_size=None):
    """Point d'entrée : charge le découpage et les statistiques de la phase 2, puis entraîne."""
    from preprocessing.preprocessing import (load_norm_stats, get_train_transforms,
                                             get_eval_transforms)
    from utils.dataset import make_loaders
    if batch_size:
        cfg.BATCH_SIZE = batch_size
    set_seed()
    torch.backends.cudnn.benchmark = True

    if not Path(cfg.SPLITS_CSV).exists() or not Path(cfg.NORM_STATS_JSON).exists():
        raise FileNotFoundError("splits.csv ou norm_stats.json introuvable : "
                                "exécutez d'abord la phase 2.")
    df = pd.read_csv(cfg.SPLITS_CSV)
    mean, std = load_norm_stats()
    train_loader, val_loader, _ = make_loaders(
        df, get_train_transforms(mean, std), get_eval_transforms(mean, std))
    print(f"Train : {len(train_loader.dataset)} coupes | Val : {len(val_loader.dataset)} coupes")

    model = UNet(cfg.IN_CHANNELS, cfg.NUM_CLASSES, base_filters=base_filters)
    return run_training(model, train_loader, val_loader,
                        epochs=epochs, lr=lr, patience=patience)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--base_filters", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=None)
    a = ap.parse_args()
    main(a.epochs, a.lr, a.patience, a.base_filters, a.batch_size)
