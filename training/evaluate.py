"""Phase 5 : évaluation du modèle entraîné.

Démarche (rigoureuse) :
  1. Le seuil de binarisation est choisi sur la VALIDATION (jamais sur le test).
  2. Le TEST est évalué une seule fois avec ce seuil (et avec 0.5 pour comparaison).
  3. Métriques globales (pixels), métriques par coupe, détails par patient.
Toutes les valeurs proviennent de l'exécution réelle du modèle.

Utilisation :  from training.evaluate import main_evaluate; main_evaluate()
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import config as cfg
from models.unet import load_model
from preprocessing.preprocessing import (load_image, load_norm_stats,
                                         get_train_transforms, get_eval_transforms)
from utils.metrics import metrics_from_counts
from utils import plots


@torch.no_grad()
def collect_probs(model, loader, device):
    """Probabilités (sigmoid) en float16 et masques en uint8, sur tout le loader."""
    model.eval()
    probs, masks = [], []
    for images, m in loader:
        p = torch.sigmoid(model(images.to(device)).float())
        probs.append(p.half().cpu())
        masks.append((m > 0.5).to(torch.uint8))
    return torch.cat(probs), torch.cat(masks)


def counts_at(probs, masks, thr, chunk=64):
    """Comptes globaux [TP, FP, FN, TN] au seuil `thr`."""
    c = np.zeros(4, dtype=np.int64)
    for i in range(0, len(probs), chunk):
        pr = probs[i:i + chunk].float() > thr
        gt = masks[i:i + chunk].bool()
        c += np.array([(pr & gt).sum().item(), (pr & ~gt).sum().item(),
                       (~pr & gt).sum().item(), (~pr & ~gt).sum().item()])
    return c


def sweep_threshold(probs, masks, thresholds=None):
    """Métriques globales pour une grille de seuils."""
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2) if thresholds is None else thresholds
    rows = []
    for t in thresholds:
        m = metrics_from_counts(counts_at(probs, masks, float(t)).tolist())
        rows.append({"threshold": float(t), **m})
    return pd.DataFrame(rows)


def slice_stats(probs, masks, thr, chunk=64):
    """Aire prédite, aire réelle, intersection et Dice pour chaque coupe."""
    pa, ga, it = [], [], []
    for i in range(0, len(probs), chunk):
        pr = probs[i:i + chunk].float() > thr
        gt = masks[i:i + chunk].bool()
        pa.append(pr.sum((1, 2, 3)).numpy())
        ga.append(gt.sum((1, 2, 3)).numpy())
        it.append((pr & gt).sum((1, 2, 3)).numpy())
    pa, ga, it = map(np.concatenate, (pa, ga, it))
    dice = np.where(ga > 0, 2 * it / np.maximum(pa + ga, 1), np.nan)  # NaN si masque vide
    return pd.DataFrame({"pred_area": pa, "gt_area": ga, "inter": it, "dice": dice})


def slice_report(stats, min_pixels=10):
    """Indicateurs par coupe. Une coupe est « prédite positive » si l'aire prédite
    >= min_pixels (paramètre arbitraire, indiqué dans le résultat)."""
    tumor = stats["gt_area"] > 0
    empty = ~tumor
    return {
        "n_tumor_slices": int(tumor.sum()),
        "n_empty_slices": int(empty.sum()),
        "dice_mean_tumor_slices": float(stats.loc[tumor, "dice"].mean()),
        "dice_median_tumor_slices": float(stats.loc[tumor, "dice"].median()),
        "slice_sensitivity": float((stats.loc[tumor, "pred_area"] >= min_pixels).mean()),
        "empty_slice_false_positive_rate": float((stats.loc[empty, "pred_area"] >= min_pixels).mean()),
        "min_pixels": min_pixels,
    }


def patient_table(stats, patients):
    """Dice agrégé par patient (toutes ses coupes)."""
    d = stats.assign(patient=np.asarray(patients))
    g = d.groupby("patient").agg(n_slices=("gt_area", "size"), gt=("gt_area", "sum"),
                                 pred=("pred_area", "sum"), inter=("inter", "sum"))
    g["dice"] = np.where(g["gt"] > 0, 2 * g["inter"] / np.maximum(g["pred"] + g["gt"], 1), np.nan)
    return g.reset_index()


def build_prediction_rows(df_split, probs, masks, stats, thr, seed=0):
    """Choisit des exemples HONNÊTES : tumeurs aléatoires, pires cas, et coupes sans tumeur."""
    rng = np.random.default_rng(seed)
    t_idx = np.where(stats["gt_area"].values > 0)[0]
    e_idx = np.where(stats["gt_area"].values == 0)[0]
    chosen = []
    if len(t_idx):
        chosen += [(i, "Tumeur (aléatoire)") for i in rng.choice(t_idx, min(3, len(t_idx)), replace=False)]
        worst = t_idx[np.argsort(stats["dice"].values[t_idx])[:2]]
        chosen += [(i, "Tumeur (pire cas)") for i in worst]
    if len(e_idx):
        fp = e_idx[np.argsort(-stats["pred_area"].values[e_idx])[:1]]
        chosen += [(i, "Sans tumeur (pire faux positif)") for i in fp]
        chosen += [(i, "Sans tumeur (aléatoire)") for i in rng.choice(e_idx, 1, replace=False)]
    rows = []
    for i, label in chosen:
        i = int(i)
        d = stats["dice"].iloc[i]
        d_txt = "n/a (masque vide)" if np.isnan(d) else f"{d:.3f}"
        rows.append({
            "image": load_image(df_split.iloc[i]["image_path"]),
            "gt": masks[i, 0].numpy().astype(np.uint8),
            "pred": (probs[i, 0].float() > thr).numpy().astype(np.uint8),
            "title": f"{label} | {df_split.iloc[i]['patient']} | Dice = {d_txt} | "
                     f"aire prédite = {int(stats['pred_area'].iloc[i])} px",
        })
    return rows


def main_evaluate(ckpt_path=None, min_pixels=10, base_filters=64):
    from utils.dataset import make_loaders
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(ckpt_path or cfg.BEST_MODEL_PATH)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Modèle introuvable : {ckpt_path}. Entraînez d'abord le modèle.")

    df = pd.read_csv(cfg.SPLITS_CSV)
    mean, std = load_norm_stats()
    _, val_loader, test_loader = make_loaders(
        df, get_train_transforms(mean, std), get_eval_transforms(mean, std))
    model = load_model(ckpt_path, device=device, base_filters=base_filters)

    # 1) Seuil choisi sur la VALIDATION
    pv, mv = collect_probs(model, val_loader, device)
    sweep = sweep_threshold(pv, mv)
    best_thr = float(sweep.loc[sweep["dice"].idxmax(), "threshold"])
    sweep.to_csv(cfg.RESULTS_DIR / "threshold_sweep_val.csv", index=False)
    plots.plot_threshold_sweep(sweep, best_thr, cfg.PLOTS_DIR / "threshold_sweep.png")
    print(f"Seuil retenu sur la validation : {best_thr:.2f}")

    # 2) Évaluation unique sur le TEST
    pt, mt = collect_probs(model, test_loader, device)
    test_df = test_loader.dataset.df
    results = {"threshold_val_tuned": best_thr, "checkpoint": str(ckpt_path)}
    for name, thr in (("thr_0.50", 0.5), ("thr_tuned", best_thr)):
        counts = counts_at(pt, mt, thr)
        stats = slice_stats(pt, mt, thr)
        results[name] = {"threshold": thr, "counts_TP_FP_FN_TN": counts.tolist(),
                         "global_metrics": metrics_from_counts(counts.tolist()),
                         "slice_metrics": slice_report(stats, min_pixels)}
        if name == "thr_tuned":
            tuned_counts, tuned_stats = counts, stats

    pat = patient_table(tuned_stats, test_df["patient"].values)
    pat.to_csv(cfg.RESULTS_DIR / "test_per_patient.csv", index=False)
    pd_ = pat["dice"].dropna()
    results["per_patient_dice"] = {"n_patients_with_tumor": int(len(pd_)),
                                   "mean": float(pd_.mean()), "std": float(pd_.std()),
                                   "min": float(pd_.min()), "max": float(pd_.max())}
    with open(cfg.RESULTS_DIR / "test_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    # 3) Graphiques
    plots.plot_training_curves(cfg.HISTORY_CSV, cfg.PLOTS_DIR)
    plots.plot_confusion_matrix(tuned_counts, best_thr, cfg.PLOTS_DIR / "confusion_matrix.png")
    rows = build_prediction_rows(test_df, pt, mt, tuned_stats, best_thr)
    plots.show_predictions(rows, cfg.PREDICTIONS_DIR / "predictions_test.png")

    # 4) Résumé
    print("\n================ RÉSULTATS SUR LE TEST ================")
    for name in ("thr_0.50", "thr_tuned"):
        r = results[name]
        g, s = r["global_metrics"], r["slice_metrics"]
        print(f"\nSeuil = {r['threshold']:.2f}")
        print("  Globales (pixels) : " + " | ".join(f"{k} = {v:.4f}" for k, v in g.items()))
        print(f"  Dice moyen sur coupes avec tumeur : {s['dice_mean_tumor_slices']:.4f} "
              f"(médiane {s['dice_median_tumor_slices']:.4f})")
        print(f"  Sensibilité par coupe : {s['slice_sensitivity']:.3f} | "
              f"faux positifs sur coupes vides : {s['empty_slice_false_positive_rate']:.3f} "
              f"(coupe positive si aire >= {min_pixels} px)")
    p = results["per_patient_dice"]
    print(f"\nDice par patient ({p['n_patients_with_tumor']} patients) : "
          f"{p['mean']:.3f} ± {p['std']:.3f} [min {p['min']:.3f}, max {p['max']:.3f}]")
    print(f"\nFichiers : {cfg.RESULTS_DIR / 'test_metrics.json'}, test_per_patient.csv, "
          f"threshold_sweep_val.csv, graphiques dans {cfg.PLOTS_DIR}")
    return results
