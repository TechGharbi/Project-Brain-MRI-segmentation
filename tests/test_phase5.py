"""Tests de la phase 5 sur des cas calculables à la main. Lancer : python tests/test_phase5.py"""
import sys
sys.path.insert(0, ".")
import numpy as np, torch
from training.evaluate import counts_at, sweep_threshold, slice_stats, slice_report, patient_table

# Coupe 0 : GT = ligne 0 (4 px) ; prédiction = 3 px de la ligne 0 + 1 px ligne 1 -> TP=3, FP=1, FN=1
# Coupe 1 : GT vide ; prédiction = 12 px (faux positif)
masks = torch.zeros(2, 1, 4, 4, dtype=torch.uint8); masks[0, 0, 0, :] = 1
probs = torch.full((2, 1, 4, 4), 0.1)
probs[0, 0, 0, :3] = 0.9; probs[0, 0, 1, 0] = 0.9; probs[1, 0, :3, :] = 0.9
probs = probs.half()

c = counts_at(probs, masks, 0.5)
assert c.tolist() == [3, 1 + 12, 1, 32 - 3 - 13 - 1], c.tolist()
print("[OK] Comptes globaux :", c.tolist())

st = slice_stats(probs, masks, 0.5)
assert abs(st["dice"].iloc[0] - 0.75) < 1e-6 and np.isnan(st["dice"].iloc[1])
rep = slice_report(st, min_pixels=10)
assert rep["n_tumor_slices"] == 1 and rep["n_empty_slices"] == 1
assert abs(rep["dice_mean_tumor_slices"] - 0.75) < 1e-6
assert rep["slice_sensitivity"] == 0.0           # coupe 0 : 4 px prédits < 10
assert rep["empty_slice_false_positive_rate"] == 1.0   # coupe 1 : 12 px >= 10
print("[OK] Métriques par coupe")

pat = patient_table(st, ["A", "B"])
assert abs(pat.loc[pat.patient == "A", "dice"].iloc[0] - 0.75) < 1e-6
assert np.isnan(pat.loc[pat.patient == "B", "dice"].iloc[0])
print("[OK] Tableau par patient")

sw = sweep_threshold(probs, masks, thresholds=[0.05, 0.5, 0.95])
assert sw.loc[sw.threshold == 0.95, "recall"].iloc[0] < 1e-3      # rien n'est prédit à 0.95
assert sw.loc[sw.threshold == 0.5, "dice"].iloc[0] > sw.loc[sw.threshold == 0.05, "dice"].iloc[0]
print("[OK] Balayage du seuil")
print("\nTous les tests de la phase 5 sont passés.")
