"""
STEP 1 - LOADING THE IMAGES
===========================
The dataset is a folder with one sub-folder per class, e.g.

    data/
      REAL/  img001.jpg, img002.jpg ...
      FAKE/  img001.jpg, img002.jpg ...

(CIFAKE already comes in this layout: train/REAL, train/FAKE, test/REAL, test/FAKE.)

For source attribution (syllabus 3.3) just add more folders, e.g.
REAL/, STABLE_DIFFUSION/, MIDJOURNEY/, GAN/ - the code handles any number of classes.

Every image is:
  1. converted to GRAYSCALE  -> frequency analysis is done on brightness (luminance),
                                the same channel JPEG compresses most carefully.
  2. resized to IMG_SIZE x IMG_SIZE -> all feature vectors must have the same length.
  3. stored as float numbers in the range 0..255.
"""
import os
import numpy as np
from PIL import Image

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def load_image_gray(path, img_size):
    """Open one image file and return it as a (img_size x img_size) grayscale float array."""
    img = Image.open(path).convert("L")                # "L" = 8-bit grayscale
    if img.size != (img_size, img_size):
        img = img.resize((img_size, img_size), Image.BICUBIC)
    return np.asarray(img, dtype=np.float64)


def class_order(class_names):
    """Put the 'real' class first so that REAL = label 0 and FAKE/AI = label 1."""
    real = [c for c in class_names if c.lower() in ("real", "0_real", "nature", "camera")]
    others = sorted(c for c in class_names if c not in real)
    return real + others


def load_folder(data_dir, img_size=32, max_per_class=None, seed=0):
    """
    Load every class sub-folder of data_dir.
    Returns: images (N, H, W), labels (N,), class_names (list), paths (list)
    max_per_class lets you use a random subset so the project runs fast.
    """
    rng = np.random.default_rng(seed)
    classes = class_order([d for d in os.listdir(data_dir)
                           if os.path.isdir(os.path.join(data_dir, d))])
    if len(classes) < 2:
        raise ValueError(f"Need at least 2 class folders inside {data_dir}, found {classes}")

    images, labels, paths = [], [], []
    for label, cls in enumerate(classes):
        folder = os.path.join(data_dir, cls)
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXTENSIONS))
        if max_per_class and len(files) > max_per_class:
            files = list(rng.choice(files, max_per_class, replace=False))
        for f in files:
            p = os.path.join(folder, f)
            images.append(load_image_gray(p, img_size))
            labels.append(label)
            paths.append(p)
        print(f"  class {label} = {cls:<20s} {len(files)} images")
    return np.stack(images), np.array(labels), classes, paths
