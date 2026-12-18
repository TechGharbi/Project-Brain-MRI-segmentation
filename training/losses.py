"""Fonctions de perte pour la segmentation : Dice Loss et combinaison BCE + Dice.

Les modèles retournent des LOGITS : la sigmoid/softmax est appliquée ici.
  - num_classes == 1 : BCEWithLogits + Dice (segmentation binaire)
  - num_classes  > 1 : CrossEntropy + Dice multi-classes
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Dice Loss différentiable (calculée par image puis moyennée).

    `smooth` évite la division par zéro et donne un Dice de 1 quand le masque
    ET la prédiction sont vides (coupes sans tumeur correctement prédites).
    """

    def __init__(self, num_classes: int = 1, smooth: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.num_classes == 1:
            probs = torch.sigmoid(logits)
            tgt = targets.float()
        else:
            probs = torch.softmax(logits, dim=1)
            if targets.dim() == 4:                 # (B,1,H,W) -> (B,H,W)
                targets = targets.squeeze(1)
            tgt = F.one_hot(targets.long(), self.num_classes).permute(0, 3, 1, 2).float()
        dims = (2, 3)
        inter = (probs * tgt).sum(dims)
        union = probs.sum(dims) + tgt.sum(dims)
        dice = (2.0 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class SegmentationLoss(nn.Module):
    """Perte combinée : bce_weight * (BCE ou CE) + dice_weight * Dice."""

    def __init__(self, num_classes: int = 1, bce_weight: float = 0.5,
                 dice_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.bce_weight, self.dice_weight = bce_weight, dice_weight
        self.dice = DiceLoss(num_classes, smooth)
        self.ce = nn.BCEWithLogitsLoss() if num_classes == 1 else nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.num_classes == 1:
            ce = self.ce(logits, targets.float())
        else:
            tgt = targets.squeeze(1) if targets.dim() == 4 else targets
            ce = self.ce(logits, tgt.long())
        return self.bce_weight * ce + self.dice_weight * self.dice(logits, targets)
