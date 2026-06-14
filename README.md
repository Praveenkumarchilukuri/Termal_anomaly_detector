# Thermal Anomaly Detector
### Computer vision project for CHESCO interview preparation

---

## What this project demonstrates

A convolutional autoencoder trained **only on normal images** to detect
manufacturing defects and thermal anomalies — directly relevant to CHESCO's
work in thermal management, manufacturing quality, and digital technologies.

---

## Setup

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install gradio matplotlib Pillow numpy

# 3. Download MVTec dataset (metal_nut category, ~50 MB)
python download_data.py

# 4. Train the autoencoder (~5-10 min on CPU, faster with GPU)
python train.py

# 5. Run inference on a single image
python predict.py --image data/test/defect/color_000.png

# Example normal image
# python predict.py --image data/test/good/000.png

# 6. Launch interactive demo UI
python app.py
```

---

## Project structure

```
thermal_anomaly_detector/
├── download_data.py   — downloads MVTec AD metal_nut dataset
├── train.py           — trains convolutional autoencoder on normal images
├── predict.py         — inference + reconstruction heatmap + Grad-CAM
├── app.py             — Gradio web UI for live demo
└── README.md
```

---

## Core concepts you'll be able to explain in the interview

### 1. Why train only on normal images?
In industrial settings, defects are rare and varied — you can't collect
labelled examples of every failure mode. Training only on normal data means
the model learns what "good" looks like. Anything it can't reconstruct well
is, by definition, unusual → anomaly.

### 2. Convolutional autoencoder
- **Encoder**: series of strided convolutions that compress the image into a
  compact latent representation (bottleneck).
- **Decoder**: transposed convolutions that reconstruct the image from the
  bottleneck.
- **Loss**: pixel-wise MSE between input and reconstruction. Low loss = model
  understood the image. High loss = something unexpected.

### 3. Reconstruction error as anomaly score
`score = mean( (original_pixel - reconstructed_pixel)^2 )`  
A scalar per image. Set a threshold on validation data to balance
precision (avoid false alarms) vs recall (catch all real defects).

### 4. Grad-CAM (explainability)
Gradient-weighted Class Activation Maps:
- Backpropagate the reconstruction loss to the last encoder feature map.
- Compute importance weight for each channel = global average of its gradient.
- Weighted sum of feature maps → spatial heatmap.
- Shows *where* in the image the anomaly is, not just *that* it exists.
- Critical for CHESCO: engineers need to trust and understand AI decisions.

### 5. Threshold calibration
Plot the ROC curve on a validation set (mix of good and defect images).
Choose the threshold that gives the best F1 or meets your precision/recall
requirement for the application.

---

## Connecting to CHESCO's work

| CHESCO topic         | Project connection                                          |
|----------------------|-------------------------------------------------------------|
| Thermal management   | Detect overheating regions in thermal camera images         |
| Manufacturing quality| Catch surface defects on metal components before assembly   |
| Digital technologies | AI + digital twin: simulate component appearance, detect drift |
| Aviation safety      | Zero-tolerance for component defects → high-recall model    |

---

## Possible extensions (mention these in the interview)

- **Train on thermal camera images** instead of RGB — directly applicable
  to CHESCO's thermal management domain.
- **Digital twin integration**: compare AI-predicted reconstruction vs CAD
  rendering to detect manufacturing drift.
- **Edge deployment**: export model to ONNX → run on a Jetson Nano next to
  the test bench (no cloud required).
- **Semi-supervised extension**: once a few labelled defects are collected,
  add a classifier head on the bottleneck features.
