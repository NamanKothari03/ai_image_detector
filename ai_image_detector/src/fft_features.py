"""
STEP 2 - FFT (FAST FOURIER TRANSFORM) FEATURES
==============================================
Idea in one line:
    The FFT rewrites an image as a sum of waves. Low frequencies = smooth areas,
    high frequencies = edges, texture, noise. AI generators enlarge their images
    with "upsampling" layers that leave a tiny repeating pattern. In the FFT that
    pattern shows up as bright dots / abnormal energy at high frequencies.

What we compute for every image:
    1. F = FFT2(image)                 -> complex 2-D spectrum
    2. shift  (fftshift)               -> move frequency 0 (the average brightness) to the centre
    3. magnitude |F| and log(1+|F|)    -> log makes the huge range of values viewable
    4. RADIAL (AZIMUTHAL) AVERAGE      -> average the spectrum over rings around the centre.
                                          ring 0 = lowest frequency, last ring = highest.
                                          Turns the 2-D spectrum into a short 1-D curve
                                          ("how much energy at each frequency").
       (This is the feature from Durall et al., CVPR 2020, "Watch your Up-Convolution".)
    5. three summary numbers:
          - high/low energy ratio  (how much energy sits in the top half of frequencies)
          - spectral slope         (how fast energy falls off; natural photos follow ~1/f^2)
          - peakiness              (strongest high-freq point vs its average -> grid artefacts)
"""
import numpy as np


def log_magnitude_spectrum(img):
    """Centred log-magnitude spectrum of a grayscale image (same size as the image)."""
    img = img - img.mean()                    # remove average brightness (the DC term)
    F = np.fft.fft2(img)                      # 2-D FFT
    F = np.fft.fftshift(F)                    # zero frequency to the centre
    return np.log1p(np.abs(F))                # log(1 + |F|)


def radial_profile(spectrum):
    """Average the 2-D spectrum over rings of equal distance from the centre."""
    h, w = spectrum.shape
    cy, cx = h // 2, w // 2
    y, x = np.indices(spectrum.shape)
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(int)   # ring number of every pixel
    n_rings = min(cy, cx)                                      # keep the full circles only
    sums = np.bincount(r.ravel(), weights=spectrum.ravel())
    counts = np.bincount(r.ravel())
    return (sums / np.maximum(counts, 1))[:n_rings]


def spectral_summary(spectrum, profile):
    """Three easy-to-explain numbers that summarise the spectrum."""
    n = len(profile)
    low, high = profile[1:n // 2].sum(), profile[n // 2:].sum()
    hl_ratio = high / (low + 1e-8)

    # slope of log-energy vs log-frequency (straight-line fit)
    f = np.arange(1, n)
    slope = np.polyfit(np.log(f), profile[1:], 1)[0]

    # peakiness: max of the outer (high-frequency) region / its mean
    h, w = spectrum.shape
    cy, cx = h // 2, w // 2
    y, x = np.indices(spectrum.shape)
    outer = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) > n / 2
    peak = spectrum[outer].max() / (spectrum[outer].mean() + 1e-8)
    return np.array([hl_ratio, slope, peak])


def fft_features(img):
    """Full FFT feature vector for one image = radial profile + 3 summary numbers."""
    spec = log_magnitude_spectrum(img)
    prof = radial_profile(spec)
    return np.concatenate([prof, spectral_summary(spec, prof)])


def extract_fft_features(images):
    """Apply fft_features to every image -> matrix (N_images, N_features)."""
    return np.stack([fft_features(im) for im in images])
