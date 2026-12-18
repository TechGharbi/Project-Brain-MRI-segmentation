"""Configuration centrale du projet : tous les chemins et hyperparamètres sont ici."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Chemin du dataset
# ---------------------------------------------------------------------------
def get_data_root() -> Path:
    """Retourne le dossier `kaggle_3m` du dataset LGG MRI Segmentation.

    Ordre de priorité :
      1. la variable d'environnement LGG_DATA_ROOT (chemin manuel) ;
      2. le téléchargement automatique via kagglehub.
    """
    env = os.environ.get("LGG_DATA_ROOT")
    if env and Path(env).exists():
        return Path(env)
    try:
        import kagglehub
        root = Path(kagglehub.dataset_download("mateuszbuda/lgg-mri-segmentation"))
    except Exception as e:
        raise RuntimeError(
            "Impossible de déterminer le chemin du dataset. Définissez la variable "
            "d'environnement LGG_DATA_ROOT ou vérifiez la configuration de kagglehub. "
            f"Erreur : {e}"
        )
    found = [p for p in root.rglob("kaggle_3m") if p.is_dir()]
    return found[0] if found else root


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
IMAGE_SIZE = 256
IN_CHANNELS = 3      # confirmé par l'inspection : images (256, 256, 3)
NUM_CLASSES = 1      # segmentation binaire (tumeur / fond)

# ---------------------------------------------------------------------------
# Découpage des données (au niveau du patient)
# ---------------------------------------------------------------------------
SEED = 42
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15

# Proportion de coupes sans tumeur conservées dans le train UNIQUEMENT
# (1.0 = tout conserver). Validation et test gardent la distribution réelle.
EMPTY_SLICE_RATIO = 0.5

# ---------------------------------------------------------------------------
# Entraînement
# ---------------------------------------------------------------------------
BATCH_SIZE = 16
NUM_WORKERS = 2

# ---------------------------------------------------------------------------
# Sorties
# ---------------------------------------------------------------------------
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
SPLITS_CSV = RESULTS_DIR / "splits.csv"
NORM_STATS_JSON = RESULTS_DIR / "norm_stats.json"
for d in (PLOTS_DIR, PREDICTIONS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---- Phase 4 : entraînement ----
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
BEST_MODEL_PATH = MODELS_DIR / "best_model.pth"
HISTORY_CSV = RESULTS_DIR / "history.csv"
EPOCHS = 50
LEARNING_RATE = 1e-3
PATIENCE = 10            # Early stopping
SCHEDULER_PATIENCE = 3   # ReduceLROnPlateau
BCE_WEIGHT, DICE_WEIGHT = 0.5, 0.5
