"""
app.py
------
Gradio web UI for the anomaly detector.
Run with:  python app.py
Then open http://localhost:7860 in your browser.

Perfect for a live demo in an interview — upload any image and see:
  - Anomaly score
  - Reconstruction
  - Heatmap + Grad-CAM overlay
  - Plain-English verdict
"""

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io

from train import ConvAutoencoder, IMG_SIZE, DEVICE, CKPT_PATH
from predict import load_image, reconstruction_heatmap, GradCAM, DEFAULT_THRESHOLD

# ── Load model once at startup ─────────────────────────────────────────────
model = ConvAutoencoder().to(DEVICE)
ckpt  = torch.load(CKPT_PATH, map_location=DEVICE)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
print(f"Model loaded (trained for {ckpt['epoch']} epochs, best loss: {ckpt['loss']:.5f})")


def run_inference(pil_image, threshold):
    """
    Takes a PIL image from Gradio, returns:
      - verdict string
      - anomaly score (float)
      - result figure (matplotlib figure)
    """
    if pil_image is None:
        return "No image provided.", 0.0, None

    # Preprocess
    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])
    image_tensor = tf(pil_image.convert("RGB")).unsqueeze(0).to(DEVICE)

    # Reconstruction
    with torch.no_grad():
        reconstructed = model(image_tensor)

    score = F.mse_loss(reconstructed, image_tensor).item()

    # Heatmap
    heatmap = reconstruction_heatmap(image_tensor.cpu(), reconstructed.cpu())

    # Grad-CAM
    model.train()
    gcam = GradCAM(model)
    gradcam_map = gcam.generate(image_tensor.cpu())
    model.eval()

    # Reconstructed as numpy
    recon_np = reconstructed.squeeze().permute(1, 2, 0).cpu().detach().numpy()
    recon_np = (recon_np * 255).clip(0, 255).astype(np.uint8)
    original_np = np.array(pil_image.resize((IMG_SIZE, IMG_SIZE)))

    # Build figure
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    verdict      = "ANOMALY DETECTED" if score > threshold else "Component OK"
    verdict_color = "red" if score > threshold else "green"
    fig.suptitle(
        f"Score: {score:.4f}  |  Threshold: {threshold:.3f}  |  {verdict}",
        fontsize=11, color=verdict_color, fontweight="bold"
    )
    axes[0].imshow(original_np);          axes[0].set_title("Input", fontsize=9)
    axes[1].imshow(recon_np);             axes[1].set_title("Reconstructed", fontsize=9)
    axes[2].imshow(heatmap, cmap="hot");  axes[2].set_title("Error map", fontsize=9)
    axes[3].imshow(original_np)
    axes[3].imshow(gradcam_map, cmap="jet", alpha=0.45)
    axes[3].set_title("Grad-CAM", fontsize=9)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()

    verdict_text = (
        f"Verdict: {verdict}\n"
        f"Anomaly score: {score:.4f} (threshold: {threshold:.3f})\n\n"
        + ("The model found regions it could NOT reconstruct well — likely a defect."
           if score > threshold
           else "The model reconstructed the image well — no anomaly detected.")
    )

    return verdict_text, round(score, 4), fig


# ── Gradio UI ──────────────────────────────────────────────────────────────
with gr.Blocks(title="Thermal Anomaly Detector") as demo:
    gr.Markdown("## Thermal / Visual Anomaly Detector\nUpload a component image to check for defects using a convolutional autoencoder trained on normal samples only.")

    with gr.Row():
        with gr.Column(scale=1):
            img_input  = gr.Image(type="pil", label="Upload component image")
            threshold  = gr.Slider(0.001, 0.1, value=DEFAULT_THRESHOLD, step=0.001,
                                   label="Anomaly threshold")
            run_btn    = gr.Button("Analyse")
        with gr.Column(scale=2):
            verdict_out = gr.Textbox(label="Result", lines=4)
            score_out   = gr.Number(label="Anomaly score")
            plot_out    = gr.Plot(label="Visualisation")

    run_btn.click(
        fn=run_inference,
        inputs=[img_input, threshold],
        outputs=[verdict_out, score_out, plot_out],
    )

    gr.Markdown("""
    **How it works:**
    1. A convolutional autoencoder was trained exclusively on *normal* (defect-free) images.
    2. It learns to reconstruct normal textures accurately.
    3. At inference, regions with high reconstruction error indicate anomalies the model has never seen.
    4. Grad-CAM highlights which spatial regions contributed most to the high reconstruction error.
    """)

if __name__ == "__main__":
    demo.launch()
