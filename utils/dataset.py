"""Dataset PyTorch et DataLoaders pour la segmentation des tumeurs cérébrales."""
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from config import config as cfg
from preprocessing.preprocessing import load_image, load_mask


class BrainMRIDataset(Dataset):
    """Retourne (image [3,H,W], masque [1,H,W]) pour chaque coupe IRM."""

    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = load_image(row["image_path"])
        mask = load_mask(row["mask_path"])
        if self.transform:
            out = self.transform(image=image, mask=mask)
            image, mask = out["image"], out["mask"]
        # Masque : (H, W) -> (1, H, W) pour correspondre à la sortie du réseau
        if not torch.is_tensor(mask):
            mask = torch.from_numpy(mask)
        return image.float(), mask.unsqueeze(0).float()


def subsample_empty(df_train: pd.DataFrame, ratio: float, seed: int = cfg.SEED) -> pd.DataFrame:
    """Conserve toutes les coupes avec tumeur et une proportion `ratio` des coupes
    sans tumeur (à utiliser uniquement sur le train)."""
    if ratio >= 1.0:
        return df_train
    tumor = df_train[df_train["has_tumor"]]
    empty = df_train[~df_train["has_tumor"]].sample(frac=ratio, random_state=seed)
    return pd.concat([tumor, empty]).sample(frac=1.0, random_state=seed)


def make_loaders(df_split: pd.DataFrame, train_tf, eval_tf):
    """Crée les DataLoaders train / validation / test."""
    train_df = subsample_empty(df_split[df_split["split"] == "train"], cfg.EMPTY_SLICE_RATIO)
    val_df = df_split[df_split["split"] == "val"]
    test_df = df_split[df_split["split"] == "test"]
    kw = dict(batch_size=cfg.BATCH_SIZE, num_workers=cfg.NUM_WORKERS,
              pin_memory=torch.cuda.is_available())
    return (
        DataLoader(BrainMRIDataset(train_df, train_tf), shuffle=True, drop_last=True, **kw),
        DataLoader(BrainMRIDataset(val_df, eval_tf), shuffle=False, **kw),
        DataLoader(BrainMRIDataset(test_df, eval_tf), shuffle=False, **kw),
    )
