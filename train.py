"""
train.py
--------
Trains a convolutional autoencoder on NORMAL images only.
The model learns to reconstruct 'good' textures/parts.
At inference, high reconstruction error = anomaly.

Key concepts covered:
  - Convolutional autoencoder architecture
  - Training on normal data only (unsupervised anomaly detection)
  - Data augmentation for small industrial datasets
  - Model checkpointing
  - Reconstruction loss (MSE)

Usage:
    python train.py
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from pathlib import Path

# ── Hyperparameters ────────────────────────────────────────────────────────
IMG_SIZE   = 256        # resize all images to 256x256
LATENT_DIM = 128        # bottleneck channels
BATCH_SIZE = 16
EPOCHS     = 50
LR         = 1e-3
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
DATA_DIR   = Path("data/train")
CKPT_PATH  = Path("model.pth")


# ── Model ──────────────────────────────────────────────────────────────────
class ConvAutoencoder(nn.Module):
    """
    Encoder compresses 3×256×256 → latent feature map.
    Decoder reconstructs back to 3×256×256.
    We use BatchNorm + ReLU throughout for stable training.
    """
    def __init__(self):
        super().__init__()

        # Encoder: progressively halve spatial dims, double channels
        self.encoder = nn.Sequential(
            # 3 × 256 × 256  →  32 × 128 × 128
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # 32 × 128 × 128  →  64 × 64 × 64
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # 64 × 64 × 64  →  128 × 32 × 32
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # 128 × 32 × 32  →  LATENT_DIM × 16 × 16
            nn.Conv2d(128, LATENT_DIM, 4, stride=2, padding=1),
            nn.BatchNorm2d(LATENT_DIM),
            nn.ReLU(inplace=True),
        )

        # Decoder: progressively double spatial dims, halve channels
        self.decoder = nn.Sequential(
            # LATENT_DIM × 16 × 16  →  128 × 32 × 32
            nn.ConvTranspose2d(LATENT_DIM, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # 128 × 32 × 32  →  64 × 64 × 64
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # 64 × 64 × 64  →  32 × 128 × 128
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # 32 × 128 × 128  →  3 × 256 × 256
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),
            nn.Sigmoid(),   # outputs in [0, 1] to match normalised input
        )

    def forward(self, x):
        z = self.encoder(x)       # compressed representation
        x_hat = self.decoder(z)   # reconstructed image
        return x_hat


# ── Data ───────────────────────────────────────────────────────────────────
def get_transforms(augment=True):
    ops = [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),          # [0,255] uint8  →  [0,1] float
    ]
    if augment:
        # Mild augmentation: industrial images shouldn't be flipped vertically
        ops.insert(1, transforms.RandomHorizontalFlip())
        ops.insert(2, transforms.RandomRotation(10))
        ops.insert(3, transforms.ColorJitter(brightness=0.1, contrast=0.1))
    return transforms.Compose(ops)


def get_dataloader():
    # ImageFolder expects subfolders; 'good/' is our only class
    dataset = datasets.ImageFolder(
        root=str(DATA_DIR),
        transform=get_transforms(augment=True),
    )
    print(f"Training samples: {len(dataset)}")
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)


# ── Training loop ──────────────────────────────────────────────────────────
def train():
    print(f"Using device: {DEVICE}")
    loader = get_dataloader()

    model     = ConvAutoencoder().to(DEVICE)
    criterion = nn.MSELoss()          # pixel-wise reconstruction error
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # Cosine annealing: gradually reduce LR to avoid overshooting
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for batch, _ in loader:           # _ = class label (always 0 = 'good')
            batch = batch.to(DEVICE)
            reconstructed = model(batch)
            loss = criterion(reconstructed, batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        scheduler.step()

        print(f"Epoch [{epoch:3d}/{EPOCHS}]  loss: {avg_loss:.5f}  lr: {scheduler.get_last_lr()[0]:.2e}")

        # Save best checkpoint
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "loss": best_loss,
            }, CKPT_PATH)

    print(f"\nTraining complete. Best loss: {best_loss:.5f}")
    print(f"Model saved to: {CKPT_PATH}")


if __name__ == "__main__":
    train()
