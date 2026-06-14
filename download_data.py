"""
download_data.py
----------------
Downloads the MVTec AD 'metal_nut' category and organises it into:
    data/
      train/good/     <- normal images only (used for training)
      test/good/      <- normal test images
      test/defect/    <- anomalous test images (bent, color, flip, scratch)

MVTec AD licence: https://www.mvtec.com/company/research/datasets/mvtec-ad
"""

import os
import tarfile
import urllib.request
import shutil
from pathlib import Path

# Official MVTec AD metal_nut dataset URL
# Source: https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads
URL = "https://www.mydrive.ch/shares/150459/c68856a21dca589b0f8ff6d4ee0f18f4/download/420937637-1629959294/metal_nut.tar.xz"

# Fallback URLs in case the primary one fails (alternative mirrors)
FALLBACK_URLS = [
    "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420938130-1629953083/metal_nut.tar.xz",
]

DEST = Path("data")

def download():
    archive = Path("metal_nut.tar.xz")
    if not archive.exists():
        print("Downloading metal_nut dataset (~50 MB)...")
        
        urls_to_try = [URL] + FALLBACK_URLS
        success = False
        
        for attempt, url in enumerate(urls_to_try, 1):
            try:
                print(f"  Attempt {attempt}/{len(urls_to_try)}: {url}")
                urllib.request.urlretrieve(url, archive)
                print("✓ Download complete.")
                success = True
                break
            except urllib.error.HTTPError as e:
                print(f"  ✗ Failed with HTTP {e.code}: {e.reason}")
            except Exception as e:
                print(f"  ✗ Failed: {e}")
        
        if not success:
            print("\n⚠ All download attempts failed.")
            print("Manual download options:")
            print("  1. Visit: https://www.mvtec.com/company/research/datasets/mvtec-ad")
            print("  2. Download 'metal_nut.tar.xz' and place it in the project root")
            print("  3. Re-run this script")
            raise RuntimeError("Unable to download dataset. Please download manually.")
    else:
        print("Archive already present, skipping download.")

    print("Extracting...")
    with tarfile.open(archive) as f:
        f.extractall(".")

    src = Path("metal_nut")

    # ── train: only 'good' images ──────────────────────────────────────────
    train_good = DEST / "train" / "good"
    train_good.mkdir(parents=True, exist_ok=True)
    for img in (src / "train" / "good").glob("*.png"):
        shutil.copy(img, train_good / img.name)

    # ── test: good ─────────────────────────────────────────────────────────
    test_good = DEST / "test" / "good"
    test_good.mkdir(parents=True, exist_ok=True)
    for img in (src / "test" / "good").glob("*.png"):
        shutil.copy(img, test_good / img.name)

    # ── test: all defect sub-folders merged into one ───────────────────────
    test_defect = DEST / "test" / "defect"
    test_defect.mkdir(parents=True, exist_ok=True)
    for subfolder in (src / "test").iterdir():
        if subfolder.is_dir() and subfolder.name != "good":
            for img in subfolder.glob("*.png"):
                shutil.copy(img, test_defect / f"{subfolder.name}_{img.name}")

    print(f"Done.  Train images : {len(list(train_good.glob('*')))}")
    print(f"       Test good    : {len(list(test_good.glob('*')))}")
    print(f"       Test defect  : {len(list(test_defect.glob('*')))}")

if __name__ == "__main__":
    download()
