"""Chargement, vérification de correspondance, découpage par patient,
data augmentation et statistiques de normalisation."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import albumentations as A
from albumentations.pytorch import ToTensorV2

from config import config as cfg


def build_dataframe(data_root: Path) -> pd.DataFrame:
    """Construit le tableau (patient, image_path, mask_path, has_tumor)
    en vérifiant que chaque masque possède bien son image."""
    rows, missing = [], 0
    for mask_path in sorted(Path(data_root).rglob("*_mask.tif")):
        img_path = mask_path.with_name(mask_path.name.replace("_mask.tif", ".tif"))
        if not img_path.exists():
            missing += 1
            continue
        mask = tifffile.imread(str(mask_path))
        rows.append({
            "patient": mask_path.parent.name,
            "image_path": str(img_path),
            "mask_path": str(mask_path),
            "has_tumor": bool((mask > 0).any()),
        })
    if not rows:
        raise ValueError("Aucune paire image/masque valide n'a été trouvée.")
    if missing:
        print(f"Avertissement : {missing} masque(s) sans image correspondante ignoré(s).")
    return pd.DataFrame(rows)


def load_image(path: str) -> np.ndarray:
    """Charge une image IRM (uint8, H x W x 3) et contrôle sa forme."""
    img = tifffile.imread(path)
    if img.ndim != 3 or img.shape[2] != cfg.IN_CHANNELS:
        raise ValueError(f"Forme inattendue {img.shape} pour le fichier {path}")
    return img


def load_mask(path: str) -> np.ndarray:
    """Charge un masque et convertit les valeurs {0, 255} en {0.0, 1.0}."""
    return (tifffile.imread(path) > 0).astype(np.float32)


def split_by_patient(df: pd.DataFrame, seed: int = cfg.SEED) -> pd.DataFrame:
    """Découpage Train/Val/Test au niveau du patient, pour éviter la fuite de données
    (les coupes voisines d'un même patient sont très similaires)."""
    patients = np.array(sorted(df["patient"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    n = len(patients)
    n_train = int(round(n * cfg.TRAIN_FRAC))
    n_val = int(round(n * cfg.VAL_FRAC))
    split_of = {}
    for p in patients[:n_train]:
        split_of[p] = "train"
    for p in patients[n_train:n_train + n_val]:
        split_of[p] = "val"
    for p in patients[n_train + n_val:]:
        split_of[p] = "test"
    out = df.copy()
    out["split"] = out["patient"].map(split_of)
    # Vérification stricte : aucun patient ne doit apparaître dans deux ensembles
    assert out.groupby("patient")["split"].nunique().max() == 1
    return out


def compute_norm_stats(df_train: pd.DataFrame, max_images: int = 500):
    """Moyenne et écart-type par canal (échelle 0-1), calculés sur le train uniquement."""
    sample = df_train.sample(min(max_images, len(df_train)), random_state=cfg.SEED)
    arr = np.stack([load_image(p) for p in sample["image_path"]]).astype(np.float32) / 255.0
    mean, std = arr.mean(axis=(0, 1, 2)), arr.std(axis=(0, 1, 2))
    std = np.maximum(std, 1e-6)
    return mean.tolist(), std.tolist()


def get_train_transforms(mean, std):
    """Augmentations d'entraînement : flips, rotation, zoom, luminosité/contraste."""
    return A.Compose([
        A.Resize(cfg.IMAGE_SIZE, cfg.IMAGE_SIZE),
        A.HorizontalFlip(p=0.5),
        # Flip vertical acceptable ici : coupes axiales, la tumeur ne dépend pas du haut/bas
        A.VerticalFlip(p=0.2),
        # Rotation + zoom (zoom avant/arrière) dans une seule transformation
        A.Affine(rotate=(-15, 15), scale=(0.9, 1.15), p=0.6),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
        A.Normalize(mean=mean, std=std, max_pixel_value=255.0),
        ToTensorV2(),
    ])


def get_eval_transforms(mean, std):
    """Transformations de validation/test/inférence : sans augmentation."""
    return A.Compose([
        A.Resize(cfg.IMAGE_SIZE, cfg.IMAGE_SIZE),
        A.Normalize(mean=mean, std=std, max_pixel_value=255.0),
        ToTensorV2(),
    ])


def save_norm_stats(mean, std, path=cfg.NORM_STATS_JSON):
    """Sauvegarde les statistiques pour les réutiliser dans Streamlit (même normalisation)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"mean": mean, "std": std}, f)


def load_norm_stats(path=cfg.NORM_STATS_JSON):
    with open(path) as f:
        d = json.load(f)
    return d["mean"], d["std"]
