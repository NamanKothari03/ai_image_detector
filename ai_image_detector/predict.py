"""
LIVE DEMO - check one image (great for the viva / presentation).

    python predict.py path/to/image.jpg
    python predict.py path/to/image.jpg --model results/best_model.joblib

It prints:
  1. the metadata verdict (Step 0)
  2. the frequency-domain verdict from the trained model + its confidence
and saves  <image>_analysis.png  showing the image, its FFT spectrum and its 8x8 DCT energy.
"""
import argparse
import os
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_loader import load_image_gray
from src.fft_features import fft_features, log_magnitude_spectrum
from src.dct_features import dct_features, block_dct
from src.metadata_check import metadata_verdict
from src.visualize import SEQ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="results/best_model.joblib")
    a = ap.parse_args()

    bundle = joblib.load(a.model)
    img = load_image_gray(a.image, bundle["img_size"])

    print("\n1) METADATA :", metadata_verdict(a.image)[0])

    f, d = fft_features(img), dct_features(img)
    x = {"FFT": f, "DCT": d, "FFT+DCT": np.concatenate([f, d])}[bundle["features"]]
    proba = bundle["model"].predict_proba(x[None, :])[0]
    k = int(np.argmax(proba))
    print(f"2) FREQUENCY: {bundle['classes'][k]}  (confidence {proba[k]:.1%})")
    print("   all classes:", {c: f"{p:.1%}" for c, p in zip(bundle["classes"], proba)})

    fig, ax = plt.subplots(1, 3, figsize=(10, 3.4))
    ax[0].imshow(img, cmap="gray"); ax[0].set_title("Image (grayscale)")
    ax[1].imshow(log_magnitude_spectrum(img), cmap=SEQ); ax[1].set_title("FFT log-magnitude")
    ax[2].imshow(np.log1p(np.abs(block_dct(img)).mean(0)), cmap=SEQ); ax[2].set_title("Mean 8x8 DCT energy")
    for a_ in ax:
        a_.set_xticks([]); a_.set_yticks([]); a_.grid(False)
    fig.suptitle(f"Prediction: {bundle['classes'][k]} ({proba[k]:.1%})")
    out = os.path.splitext(a.image)[0] + "_analysis.png"
    fig.savefig(out, bbox_inches="tight", dpi=130)
    print("   figure saved to", out)


if __name__ == "__main__":
    main()
