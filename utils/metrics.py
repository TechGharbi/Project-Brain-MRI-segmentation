"""Métriques de segmentation binaire : Dice, IoU, Precision, Recall, Accuracy.

Les métriques « globales » sont calculées à partir des comptes TP/FP/FN/TN cumulés sur
TOUT l'ensemble (niveau pixel). C'est plus stable qu'une moyenne de scores par image.
Attention : l'Accuracy est gonflée par le fond (très majoritaire) -> à interpréter
avec prudence ; le Dice et l'IoU sont les métriques de référence.
"""
import torch


@torch.no_grad()
def confusion_counts(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5):
    """Retourne un tenseur int64 [TP, FP, FN, TN] pour un batch (segmentation binaire)."""
    preds = torch.sigmoid(logits) > threshold
    gt = targets > 0.5
    tp = (preds & gt).sum()
    fp = (preds & ~gt).sum()
    fn = (~preds & gt).sum()
    tn = (~preds & ~gt).sum()
    return torch.stack([tp, fp, fn, tn]).long()


def metrics_from_counts(counts, eps: float = 1e-7) -> dict:
    """Calcule les métriques à partir de [TP, FP, FN, TN] (tenseur ou liste)."""
    tp, fp, fn, tn = [float(c) for c in counts]
    return {
        "dice": 2 * tp / (2 * tp + fp + fn + eps),
        "iou": tp / (tp + fp + fn + eps),
        "precision": tp / (tp + fp + eps),
        "recall": tp / (tp + fn + eps),
        "accuracy": (tp + tn) / (tp + fp + fn + tn + eps),
    }


@torch.no_grad()
def per_slice_dice(logits: torch.Tensor, targets: torch.Tensor,
                   threshold: float = 0.5, eps: float = 1e-7) -> torch.Tensor:
    """Dice par coupe (vecteur de taille B). NaN pour les coupes dont le masque est vide :
    utiliser torch.nanmean pour moyenner uniquement sur les coupes avec tumeur."""
    preds = (torch.sigmoid(logits) > threshold).float()
    gt = (targets > 0.5).float()
    inter = (preds * gt).sum((1, 2, 3))
    denom = preds.sum((1, 2, 3)) + gt.sum((1, 2, 3))
    dice = 2 * inter / (denom + eps)
    dice[gt.sum((1, 2, 3)) == 0] = float("nan")
    return dice
