"""Graphiques de la phase 5 : courbes d'entraînement, matrice de confusion,
balayage du seuil et comparaison visuelle des prédictions."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

from utils.visualization import overlay_mask


def plot_training_curves(history_csv, save_dir):
    """Courbes de perte, Dice/IoU, Precision/Recall et learning rate (à partir de history.csv)."""
    df = pd.read_csv(history_csv)
    save_dir = Path(save_dir); save_dir.mkdir(parents=True, exist_ok=True)
    best = int(df.loc[df["val_dice"].idxmax(), "epoch"])

    def _fig(cols_labels, title, ylabel, fname, logy=False):
        fig, ax = plt.subplots(figsize=(7, 4))
        for col, label in cols_labels:
            ax.plot(df["epoch"], df[col], label=label)
        ax.axvline(best, color="gray", ls="--", lw=1, label=f"Meilleure époque ({best})")
        ax.set_title(title); ax.set_xlabel("Époque"); ax.set_ylabel(ylabel)
        if logy:
            ax.set_yscale("log")
        ax.grid(alpha=0.3); ax.legend()
        fig.tight_layout(); fig.savefig(save_dir / fname, dpi=150); plt.show()

    _fig([("train_loss", "Perte d'entraînement"), ("val_loss", "Perte de validation")],
         "Courbes de perte (Dice + BCE)", "Perte", "loss_curves.png")
    _fig([("val_dice", "Dice (validation)"), ("val_iou", "IoU (validation)")],
         "Dice et IoU sur la validation", "Score", "dice_iou_curves.png")
    _fig([("val_precision", "Precision"), ("val_recall", "Recall")],
         "Precision et Recall sur la validation", "Score", "precision_recall_curves.png")
    _fig([("lr", "Learning rate")], "Évolution du learning rate", "LR",
         "lr_curve.png", logy=True)


def plot_confusion_matrix(counts, threshold, save_path):
    """Matrice de confusion au niveau pixel. counts = [TP, FP, FN, TN].
    Normalisée par ligne (classe réelle) ; les effectifs bruts sont indiqués."""
    tp, fp, fn, tn = [int(c) for c in counts]
    cm = np.array([[tn, fp], [fn, tp]], dtype=np.float64)
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{100 * norm[i, j]:.2f}%\n({int(cm[i, j]):,})", ha="center",
                    va="center", color="white" if norm[i, j] > 0.5 else "black", fontsize=10)
    ax.set_xticks([0, 1], ["Fond", "Tumeur"]); ax.set_yticks([0, 1], ["Fond", "Tumeur"])
    ax.set_xlabel("Classe prédite"); ax.set_ylabel("Classe réelle")
    ax.set_title(f"Matrice de confusion (pixels, seuil = {threshold:.2f})")
    fig.tight_layout(); fig.savefig(save_path, dpi=150); plt.show()


def plot_threshold_sweep(sweep_df, best_thr, save_path):
    """Dice / IoU / Precision / Recall en fonction du seuil (calculé sur la validation)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for col in ("dice", "iou", "precision", "recall"):
        ax.plot(sweep_df["threshold"], sweep_df[col], marker="o", ms=3, label=col.capitalize())
    ax.axvline(best_thr, color="gray", ls="--", lw=1, label=f"Seuil retenu ({best_thr:.2f})")
    ax.set_xlabel("Seuil de binarisation"); ax.set_ylabel("Score")
    ax.set_title("Choix du seuil sur la validation"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(save_path, dpi=150); plt.show()


def show_predictions(rows, save_path):
    """rows : liste de dict(image, gt, pred, title). Colonnes : Image | Vérité terrain |
    Prédiction | Superposition (prédiction en cyan). La description de chaque ligne est
    écrite au-dessus de la ligne ; les noms de colonnes uniquement sur la première."""
    n = len(rows)
    fig, axes = plt.subplots(n, 4, figsize=(12, 3.5 * n))
    axes = np.atleast_2d(axes)
    names = ("Image IRM", "Vérité terrain", "Prédiction", "Superposition")
    for k, (ax_row, r) in enumerate(zip(axes, rows)):
        panels = (r["image"], r["gt"], r["pred"], overlay_mask(r["image"], r["pred"]))
        for j, (ax, data) in enumerate(zip(ax_row, panels)):
            ax.imshow(data, cmap="gray" if data.ndim == 2 else None,
                      vmin=0 if data.ndim == 2 else None, vmax=1 if data.ndim == 2 else None)
            ax.axis("off")
            if k == 0:
                ax.set_title(names[j], fontsize=9, pad=30 if j == 0 else 6)
        ax_row[0].text(0, 1.03, r["title"], transform=ax_row[0].transAxes,
                       fontsize=8, va="bottom", ha="left")
    fig.subplots_adjust(hspace=0.22, wspace=0.05, top=0.97, bottom=0.01)
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.show()