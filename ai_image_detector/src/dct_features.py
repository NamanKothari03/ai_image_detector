"""
STEP 3 - DCT (DISCRETE COSINE TRANSFORM) FEATURES
=================================================
Idea in one line:
    The DCT is like the FFT but uses only cosine waves (real numbers, no complex part).
    It is the transform used inside JPEG and in transform-domain steganography and
    watermarking (Syllabus Unit 2). JPEG cuts the image into 8x8 blocks and applies the
    DCT to each block, so we do exactly the same.

What we compute for every image:
    1. cut the image into 8x8 blocks
    2. 2-D DCT of every block           -> 64 coefficients per block
                                           position (0,0) = DC (block average)
                                           top-left = low freq, bottom-right = high freq
    3. for each of the 64 positions, across all blocks of the image:
         - mean of |coefficient|   (how much energy that frequency usually has)
         - std  of  coefficient    (how much it varies)
       log-scaled -> 128 numbers per image.
    (Approach follows Frank et al., ICML 2020, "Leveraging Frequency Analysis for
     Deep Fake Image Recognition".)

Why it works: real camera photos and generator outputs distribute energy differently
over these 64 frequencies, especially the high-frequency (bottom-right) ones.
"""
import numpy as np
from scipy.fft import dctn

BLOCK = 8


def image_to_blocks(img, block=BLOCK):
    """Cut image into non-overlapping block x block tiles -> array (n_blocks, block, block)."""
    h, w = img.shape
    h, w = h - h % block, w - w % block                 # drop leftover border pixels
    img = img[:h, :w]
    return (img.reshape(h // block, block, w // block, block)
               .swapaxes(1, 2)
               .reshape(-1, block, block))


def block_dct(img, block=BLOCK):
    """2-D DCT (type II, orthonormal - same as JPEG) of every 8x8 block."""
    blocks = image_to_blocks(img - 128.0, block)        # JPEG also shifts pixels by -128
    return dctn(blocks, type=2, axes=(1, 2), norm="ortho")


def dct_features(img):
    """128 numbers: log mean |coef| and log std of coef for the 64 DCT positions."""
    coefs = block_dct(img)                               # (n_blocks, 8, 8)
    mean_abs = np.abs(coefs).mean(axis=0).ravel()
    std = coefs.std(axis=0).ravel()
    return np.concatenate([np.log1p(mean_abs), np.log1p(std)])


def extract_dct_features(images):
    return np.stack([dct_features(im) for im in images])


def average_dct_energy(images):
    """Average log |DCT| per 8x8 position over many images (for the heat-map figure)."""
    return np.mean([np.log1p(np.abs(block_dct(im)).mean(axis=0)) for im in images], axis=0)
