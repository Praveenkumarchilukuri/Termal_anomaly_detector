"""
predict.py
----------
Loads a trained autoencoder and runs anomaly detection on a single image.

Two outputs:
  1. Anomaly score  - scalar, higher = more anomalous
  2. Heatmap        - pixel-level map of WHERE the anomaly is (reconstruction error map)
     Optionally overlaid with Grad-CAM for explainability.

Key concepts covered:
  - Inference mode (torch.no_grad)
  - Reconstruction error as anomaly score
  - Per-pixel MSE heatmap
  - Grad-CAM: gradient-weighted class activation map for explainability
  - Threshold-based binary decision

Usage:
    python predict.py --image path/to/image.png [--threshold 0.02]
"""

import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path

from train import ConvAutoencoder, IMG_SIZE, DEVICE, CKPT_PATH

# ── Default anomaly threshold (tune this on your validation set) ───────────
# Mean pixel MSE above this value → flag as anomalous
DEFAULT_THRESHOLD = 0.02


# ── Image loading ──────────────────────────────────────────────────────────
def load_image(path: str) -> torch.Tensor:
    """Load image → normalised tensor of shape [1, 3, H, W]."""
    img = Image.open(path).convert("RGB")
    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])
    return tf(img).unsqueeze(0)   # add batch dimension


# ── Reconstruction error heatmap ───────────────────────────────────────────
def reconstruction_heatmap(original: torch.Tensor, reconstructed: torch.Tensor) -> np.ndarray:
    """
    Per-pixel squared error averaged over colour channels.
    Returns a 2D numpy array in [0, 1].
    """
    error = (original - reconstructed) ** 2          # [1, 3, H, W]
    heatmap = error.mean(dim=1).squeeze().cpu().numpy()  # [H, W]
    # Normalise to [0,1] for visualisation
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    return heatmap


# ── Grad-CAM ───────────────────────────────────────────────────────────────
class GradCAM:
    """
    Gradient-weighted Class Activation Map for an autoencoder.

    For anomaly detection we don't have a classification head, so we use
    the total reconstruction loss as the 'score' to backpropagate.
    The gradients of the loss w.r.t. the last encoder feature map tell us
    which spatial regions contributed most to the reconstruction error.
    """
    def __init__(self, model: ConvAutoencoder):
        self.model = model
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        # Hook onto the last encoder conv layer
        last_encoder_layer = self.model.encoder[-3]  # last Conv2d before final activation

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        last_encoder_layer.register_forward_hook(forward_hook)
        last_encoder_layer.register_full_backward_hook(backward_hook)

    def generate(self, image: torch.Tensor) -> np.ndarray:
        image = image.to(DEVICE).requires_grad_(True)
        reconstructed = self.model(image)

        # Score = total reconstruction loss (we want high-error regions)
        loss = F.mse_loss(reconstructed, image)
        self.model.zero_grad()
        loss.backward()

        # Global average pooling of gradients over spatial dims
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)   # [1, C, 1, 1]
        cam = (weights * self.activations).sum(dim=1).squeeze()    # [H, W]
        cam = F.relu(torch.tensor(cam.numpy()))                    # keep only positive
        cam = cam.numpy()

        # Resize to original image size
        cam = np.array(Image.fromarray(cam).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


# ── Visualisation ──────────────────────────────────────────────────────────
def visualise(image_path: str, score: float, threshold: float,
              heatmap: np.ndarray, gradcam: np.ndarray,
              reconstructed_np: np.ndarray):

    original_np = np.array(Image.open(image_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
    verdict = "ANOMALY DETECTED" if score > threshold else "OK"
    verdict_color = "red" if score > threshold else "green"

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle(
        f"Anomaly score: {score:.4f}  |  Threshold: {threshold}  |  Verdict: {verdict}",
        fontsize=13, color=verdict_color, fontweight="bold"
    )

    axes[0].imshow(original_np);          axes[0].set_title("Input image")
    axes[1].imshow(reconstructed_np);     axes[1].set_title("Reconstructed")
    axes[2].imshow(heatmap, cmap="hot");  axes[2].set_title("Reconstruction error map")

    # Grad-CAM overlay
    axes[3].imshow(original_np)
    axes[3].imshow(gradcam, cmap="jet", alpha=0.45)
    axes[3].set_title("Grad-CAM overlay")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    out_path = Path(image_path).stem + "_result.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Result saved to: {out_path}")
    plt.show()


# ── Main ───────────────────────────────────────────────────────────────────
def predict(image_path: str, threshold: float = DEFAULT_THRESHOLD):
    # Load model
    model = ConvAutoencoder().to(DEVICE)
    ckpt  = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint (epoch {ckpt['epoch']}, loss {ckpt['loss']:.5f})")

    # Load image
    image = load_image(image_path).to(DEVICE)

    # Reconstruction
    with torch.no_grad():
        reconstructed = model(image)

    # Anomaly score = mean pixel-wise MSE
    score = F.mse_loss(reconstructed, image).item()

    # Per-pixel heatmap
    heatmap = reconstruction_heatmap(image.cpu(), reconstructed.cpu())

    # Grad-CAM (needs gradients, so call outside no_grad)
    model.train()   # enable dropout/BN in training mode for gradient flow
    gcam = GradCAM(model)
    gradcam_map = gcam.generate(image.cpu())

    # Convert reconstructed tensor → numpy image
    recon_np = reconstructed.squeeze().permute(1, 2, 0).cpu().detach().numpy()
    recon_np = (recon_np * 255).clip(0, 255).astype(np.uint8)

    print(f"\nAnomaly score : {score:.4f}")
    print(f"Threshold     : {threshold}")
    print(f"Verdict       : {'ANOMALY DETECTED' if score > threshold else 'OK (normal)'}")

    visualise(image_path, score, threshold, heatmap, gradcam_map, recon_np)
    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Thermal anomaly detector - predict on a single image")
    parser.add_argument("--image",     required=True, help="Path to input image")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help=f"Anomaly score threshold (default: {DEFAULT_THRESHOLD})")
    args = parser.parse_args()
    predict(args.image, args.threshold)
