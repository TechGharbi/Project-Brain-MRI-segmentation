"""Visualisation des images IRM, des masques (vérité terrain) et des superpositions."""
import numpy as np
import matplotlib.pyplot as plt

from preprocessing.preprocessing import load_image, load_mask


def overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float = 0.45,
                 color=(0, 229, 255)) -> np.ndarray:
    """Superpose le masque en cyan sur l'image. image : uint8 HxWx3, mask : HxW (0/1)."""
    out = image.astype(np.float32).copy()
    m = mask > 0.5
    out[m] = (1 - alpha) * out[m] + alpha * np.array(color, dtype=np.float32)
    return out.clip(0, 255).astype(np.uint8)


def show_samples(df, n: int = 6, tumor_only: bool = True, save_path=None, seed: int = 0):
    """Une ligne par échantillon : Image | Vérité terrain | Superposition."""
    pool = df[df["has_tumor"]] if tumor_only else df
    sample = pool.sample(min(n, len(pool)), random_state=seed)
    fig, axes = plt.subplots(len(sample), 3, figsize=(9, 3 * len(sample)))
    axes = np.atleast_2d(axes)
    for ax_row, (_, r) in zip(axes, sample.iterrows()):
        img, msk = load_image(r["image_path"]), load_mask(r["mask_path"])
        for ax, data, title, cmap in zip(
                ax_row, (img, msk, overlay_mask(img, msk)),
                ("Image IRM", "Vérité terrain", "Superposition"), (None, "gray", None)):
            ax.imshow(data, cmap=cmap)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        ax_row[0].set_ylabel(r["patient"], fontsize=7)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def show_channels(image_path: str, save_path=None):
    """Affiche séparément les 3 canaux d'une image (vérification visuelle de leur sens)."""
    img = load_image(image_path)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for i, ax in enumerate(axes):
        ax.imshow(img[..., i], cmap="gray")
        ax.set_title(f"Canal {i}")
        ax.axis("off")
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
