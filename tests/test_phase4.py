"""Tests de la phase 4 : pertes, métriques et boucle d'entraînement (données synthétiques).
Lancer depuis la racine du projet : python tests/test_phase4.py"""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, ".")
import torch
from torch.utils.data import TensorDataset, DataLoader

from training.losses import DiceLoss, SegmentationLoss
from utils.metrics import confusion_counts, metrics_from_counts, per_slice_dice
from models.unet import UNet, load_model
from training.train import run_training, EarlyStopping

# --- 1) Dice Loss ---------------------------------------------------------
mask = torch.zeros(2, 1, 8, 8); mask[0, :, 2:6, 2:6] = 1       # image 0 : tumeur, image 1 : vide
perfect = (mask * 2 - 1) * 20                                  # logits parfaits
inverted = -perfect
dl = DiceLoss()
assert dl(perfect, mask).item() < 0.01
assert dl(inverted, mask).item() > 0.5
print("[OK] Dice Loss : parfait = %.4f | inversé = %.4f" % (dl(perfect, mask), dl(inverted, mask)))
assert SegmentationLoss()(perfect, mask).item() < 0.05
# Multi-classes
lg = torch.randn(2, 3, 8, 8); tg = torch.randint(0, 3, (2, 1, 8, 8))
assert SegmentationLoss(num_classes=3)(lg, tg).item() > 0
print("[OK] Perte combinée (binaire et multi-classes)")

# --- 2) Métriques : cas calculé à la main --------------------------------
# GT : 4 pixels positifs ; prédiction : 3 TP + 1 FP -> TP=3, FP=1, FN=1, TN=11 (sur 16 pixels)
gt = torch.zeros(1, 1, 4, 4); gt[0, 0, 0, :] = 1
pr = torch.full((1, 1, 4, 4), -10.0); pr[0, 0, 0, :3] = 10; pr[0, 0, 1, 0] = 10
c = confusion_counts(pr, gt)
assert c.tolist() == [3, 1, 1, 11], c.tolist()
m = metrics_from_counts(c.tolist())
assert abs(m["dice"] - 0.75) < 1e-4 and abs(m["iou"] - 0.6) < 1e-4
assert abs(m["precision"] - 0.75) < 1e-4 and abs(m["recall"] - 0.75) < 1e-4
assert abs(m["accuracy"] - 14 / 16) < 1e-4
print("[OK] Métriques : Dice=0.75, IoU=0.60, Precision=0.75, Recall=0.75, Accuracy=0.875")
d = per_slice_dice(torch.cat([pr, pr]), torch.cat([gt, torch.zeros_like(gt)]))
assert abs(d[0].item() - 0.75) < 1e-4 and torch.isnan(d[1])
print("[OK] Dice par coupe (NaN pour masque vide)")

# --- 3) Early stopping ----------------------------------------------------
es = EarlyStopping(patience=2)
assert es.step(0.5) and not es.step(0.5) and not es.stop
es.step(0.4); assert es.stop
print("[OK] Early stopping")

# --- 4) Boucle d'entraînement complète sur données synthétiques ------------
torch.manual_seed(0)
x = torch.randn(48, 3, 64, 64); y = (x[:, :1] > 0.5).float()
tl = DataLoader(TensorDataset(x[:32], y[:32]), batch_size=8, shuffle=True, drop_last=True)
vl = DataLoader(TensorDataset(x[32:], y[32:]), batch_size=8)
with tempfile.TemporaryDirectory() as tmp:
    ck, hist = Path(tmp) / "best.pth", Path(tmp) / "hist.csv"
    h = run_training(UNet(3, 1, base_filters=8), tl, vl, epochs=6, lr=3e-3, patience=4,
                     ckpt_path=ck, history_path=hist)
    assert ck.exists() and hist.exists() and len(h) >= 1
    assert h["train_loss"].iloc[-1] < h["train_loss"].iloc[0], "la perte n'a pas diminué"
    model = load_model(ck, base_filters=8)
    assert model(x[:2]).shape == (2, 1, 64, 64)
print("[OK] Entraînement : perte %.3f -> %.3f | meilleur Dice val %.3f"
      % (h["train_loss"].iloc[0], h["train_loss"].iloc[-1], h["val_dice"].max()))
print("\nTous les tests de la phase 4 sont passés.")
