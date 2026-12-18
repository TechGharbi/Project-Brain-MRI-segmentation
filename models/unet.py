"""Architecture U-Net (PyTorch) pour la segmentation sémantique d'images IRM.

Structure :
  - Encodeur    : 4 étages (double convolution -> MaxPool), les features avant
                  le pooling sont conservées pour les skip connections.
  - Bottleneck  : double convolution profonde (extraction des caractéristiques abstraites).
  - Décodeur    : 4 étages (upsampling -> concaténation avec le skip -> double convolution).
  - Sortie      : convolution 1x1 donnant `num_classes` canaux (logits).

IMPORTANT : le modèle retourne des LOGITS (sans Sigmoid/Softmax).
  - Binaire (num_classes=1) : utiliser BCEWithLogitsLoss + Dice (avec sigmoid dans la loss).
  - Multi-classes (num_classes>1) : utiliser CrossEntropyLoss.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Bloc convolutionnel : (Conv3x3 -> BatchNorm -> ReLU) x 2."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        layers += [
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """Étage de l'encodeur : MaxPool 2x2 puis DoubleConv."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    """Étage du décodeur : upsampling, concaténation avec le skip, DoubleConv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, bilinear: bool = False):
        super().__init__()
        if bilinear:
            # Interpolation bilinéaire (sans paramètres) + conv 1x1 pour réduire les canaux
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(in_ch, in_ch // 2, kernel_size=1),
            )
            up_ch = in_ch // 2
        else:
            # Convolution transposée (apprise)
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            up_ch = in_ch // 2
        self.conv = DoubleConv(up_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # Sécurité si la taille d'entrée n'est pas divisible par 16 : on aligne sur le skip
        dh, dw = skip.size(2) - x.size(2), skip.size(3) - x.size(3)
        if dh != 0 or dw != 0:
            x = F.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    """U-Net configurable.

    Args:
        in_channels : nombre de canaux d'entrée (3 pour le dataset LGG).
        num_classes : nombre de classes de sortie (1 = segmentation binaire).
        base_filters: nombre de filtres du premier étage (64 = U-Net original).
        bilinear    : True pour l'upsampling bilinéaire au lieu de la conv transposée.
        dropout     : dropout (Dropout2d) appliqué dans le bottleneck.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 1,
                 base_filters: int = 64, bilinear: bool = False, dropout: float = 0.0):
        super().__init__()
        if in_channels < 1 or num_classes < 1 or base_filters < 1:
            raise ValueError("in_channels, num_classes et base_filters doivent être >= 1.")
        f = base_filters
        self.in_channels, self.num_classes = in_channels, num_classes

        # Encodeur
        self.inc = DoubleConv(in_channels, f)          # 1x   : f
        self.down1 = Down(f, f * 2)                    # 1/2  : 2f
        self.down2 = Down(f * 2, f * 4)                # 1/4  : 4f
        self.down3 = Down(f * 4, f * 8)                # 1/8  : 8f

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(f * 8, f * 16, dropout=dropout),  # 1/16 : 16f
        )

        # Décodeur
        self.up1 = Up(f * 16, f * 8, f * 8, bilinear)
        self.up2 = Up(f * 8, f * 4, f * 4, bilinear)
        self.up3 = Up(f * 4, f * 2, f * 2, bilinear)
        self.up4 = Up(f * 2, f, f, bilinear)

        # Sortie : convolution 1x1 -> logits
        self.outc = nn.Conv2d(f, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        """Initialisation de He (Kaiming), adaptée aux activations ReLU."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        xb = self.bottleneck(x4)
        x = self.up1(xb, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)  # logits


def count_parameters(model: nn.Module) -> int:
    """Nombre de paramètres entraînables."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(model: nn.Module, path, extra: dict | None = None):
    """Sauvegarde les poids + la configuration (pour recharger sans ambiguïté)."""
    torch.save({
        "state_dict": model.state_dict(),
        "config": {"in_channels": model.in_channels, "num_classes": model.num_classes},
        **(extra or {}),
    }, path)


def load_model(path, device: str = "cpu", **unet_kwargs) -> UNet:
    """Recharge un modèle entraîné. Les paramètres de structure (base_filters, bilinear...)
    doivent être identiques à ceux de l'entraînement."""
    ckpt = torch.load(path, map_location=device)
    if "state_dict" not in ckpt:
        raise ValueError("Checkpoint invalide : clé 'state_dict' absente.")
    cfg = ckpt.get("config", {})
    model = UNet(in_channels=cfg.get("in_channels", 3),
                 num_classes=cfg.get("num_classes", 1), **unet_kwargs)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()
