"""Tests de la phase 3 : forme des sorties, gradients, configurabilité, sauvegarde/rechargement.
Lancer depuis la racine du projet : python tests/test_unet.py"""
import sys, tempfile, os
sys.path.insert(0, ".")
import torch
from models.unet import UNet, count_parameters, save_checkpoint, load_model

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Périphérique :", device)

# 1) Forme de sortie (binaire, config du projet)
model = UNet(in_channels=3, num_classes=1).to(device)
x = torch.randn(2, 3, 256, 256, device=device)
y = model(x)
assert y.shape == (2, 1, 256, 256), y.shape
print(f"[OK] Sortie binaire : {tuple(y.shape)} | paramètres : {count_parameters(model):,}")

# 2) Configurabilité : multi-classes, entrée à 1 canal, filtres réduits, bilinéaire
m2 = UNet(in_channels=1, num_classes=4, base_filters=16, bilinear=True).to(device)
assert m2(torch.randn(2, 1, 128, 128, device=device)).shape == (2, 4, 128, 128)
print("[OK] Configuration multi-classes / 1 canal / bilinéaire")

# 3) Taille non divisible par 16 (robustesse du padding)
assert m2(torch.randn(1, 1, 130, 126, device=device)).shape == (1, 4, 130, 126)
print("[OK] Taille d'entrée arbitraire")

# 4) Les gradients atteignent toutes les couches
model.train()
loss = torch.nn.functional.binary_cross_entropy_with_logits(
    model(x), torch.randint(0, 2, (2, 1, 256, 256), device=device).float())
loss.backward()
no_grad = [n for n, p in model.named_parameters() if p.grad is None]
assert not no_grad, f"Paramètres sans gradient : {no_grad[:3]}"
print("[OK] Gradients présents sur tous les paramètres | loss initiale = %.4f" % loss.item())

# 5) Sauvegarde / rechargement : sorties identiques en mode eval
model.eval()
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "test.pth")
    save_checkpoint(model, p)
    reloaded = load_model(p, device=device)
with torch.no_grad():
    assert torch.allclose(model(x), reloaded(x), atol=1e-5)
print("[OK] Sauvegarde/rechargement identiques")

# 6) Capacité à sur-apprendre une mini-batch (preuve que l'apprentissage fonctionne)
torch.manual_seed(0)
small = UNet(3, 1, base_filters=8).to(device).train()
opt = torch.optim.Adam(small.parameters(), lr=1e-2)
xs = torch.randn(4, 3, 64, 64, device=device)
ys = (xs[:, :1] > 0).float()
first = None
for i in range(60):
    opt.zero_grad()
    l = torch.nn.functional.binary_cross_entropy_with_logits(small(xs), ys)
    l.backward(); opt.step()
    first = first if first is not None else l.item()
print("[OK] Sur-apprentissage mini-batch : loss %.3f -> %.3f" % (first, l.item()))
assert l.item() < first * 0.5
print("\nTous les tests de la phase 3 sont passés.")
