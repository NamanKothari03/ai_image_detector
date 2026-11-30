"""
STEP 6 - ROBUSTNESS: STANDARD ATTACKS            Syllabus 4.3: "Robustness and attacks evaluation"
=====================================
A forensic detector is only useful if it still works after the everyday processing
an image goes through on the internet. These are the same "standard attacks" used to
test watermarks (StirMark-style). Each function takes a grayscale image (0..255 float)
and returns the attacked image of the same size.

  jpeg      - lossy re-compression (WhatsApp / social media). Quantises DCT coefficients,
              which directly destroys high-frequency evidence.
  resize    - shrink then enlarge back (thumbnailing). Acts as a low-pass filter.
  blur      - Gaussian blur. Removes high frequencies.
  noise     - additive Gaussian noise. Adds high-frequency energy that can hide artefacts.
  median    - median filter (non-linear smoothing, often used to hide traces).
  crop      - cut a border and resize back. Shifts the block grid used by JPEG/DCT.
"""
import io
import numpy as np
from PIL import Image, ImageFilter


def _to_pil(img):
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))   # 2-D uint8 -> grayscale


def _to_np(pil):
    return np.asarray(pil, dtype=np.float64)


def jpeg(img, quality):
    buf = io.BytesIO()
    _to_pil(img).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return _to_np(Image.open(buf).convert("L"))


def resize(img, scale):
    h, w = img.shape
    small = _to_pil(img).resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    return _to_np(small.resize((w, h), Image.BILINEAR))


def blur(img, sigma):
    return _to_np(_to_pil(img).filter(ImageFilter.GaussianBlur(radius=sigma)))


def noise(img, std, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, std, img.shape), 0, 255)


def median(img, size):
    return _to_np(_to_pil(img).filter(ImageFilter.MedianFilter(size=int(size))))


def crop(img, fraction):
    h, w = img.shape
    dy, dx = int(h * fraction / 2), int(w * fraction / 2)
    cropped = _to_pil(img[dy:h - dy, dx:w - dx])
    return _to_np(cropped.resize((w, h), Image.BILINEAR))


# name -> (function, list of strengths to test, label of the strength axis)
ATTACKS = {
    "JPEG compression": (jpeg,   [95, 90, 80, 70, 50], "JPEG quality"),
    "Resize (down-up)": (resize, [0.9, 0.75, 0.5],     "scale factor"),
    "Gaussian blur":    (blur,   [0.5, 1.0, 1.5],      "sigma (px)"),
    "Gaussian noise":   (noise,  [2, 5, 10],           "noise std"),
    "Median filter":    (median, [3, 5],               "kernel size"),
    "Crop + resize":    (crop,   [0.1, 0.2],           "fraction cropped"),
}


def apply_attack(images, fn, strength):
    return np.stack([fn(im, strength) for im in images])
