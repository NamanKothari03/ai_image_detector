"""
DEMO DATASET (SIMULATED) - lets the whole pipeline run with NO internet download.

!! These are NOT real AI images. Use CIFAKE (see README) for the results in your report. !!

How it is built:
  REAL  : random crops of real photographs bundled with scikit-image / scikit-learn,
          shrunk to 32x32 with proper anti-aliasing (like a camera photo resized).
  "FAKE": random crops of the same photos, shrunk to 16x16, then enlarged back to 32x32
          with a TRANSPOSED-CONVOLUTION style upsampler (insert zeros between pixels, then
          filter with an uneven kernel) - exactly the operation inside GAN / diffusion
          decoders that causes the "checkerboard" artefact. So the fake class carries a
          *genuine* upsampling fingerprint, which makes it a fair teaching example of WHY
          the frequency method works.
"""
import os
import numpy as np
from PIL import Image
from scipy.ndimage import convolve1d


def _source_photos():
    from skimage import data
    from sklearn.datasets import load_sample_images
    photos = [data.astronaut(), data.chelsea(), data.coffee(), data.rocket(),
              data.immunohistochemistry(), data.camera(), data.coins(), data.moon(),
              data.page(), data.grass(), data.gravel(), data.brick()]
    photos += list(load_sample_images().images)
    out = []
    for p in photos:
        g = p if p.ndim == 2 else (0.299 * p[..., 0] + 0.587 * p[..., 1] + 0.114 * p[..., 2])
        out.append(g.astype(np.float64))
    return out


def _random_crop(rng, photo, min_s=48, max_s=128):
    h, w = photo.shape
    s = int(rng.integers(min_s, min(max_s, h, w)))
    y, x = rng.integers(0, h - s), rng.integers(0, w - s)
    return photo[y:y + s, x:x + s]


def _resize(arr, size):
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return np.asarray(im.resize((size, size), Image.LANCZOS), dtype=np.float64)


def transposed_conv_upsample(small, rng):
    """x2 upsampling the way a generator's transposed convolution does it."""
    h, w = small.shape
    up = np.zeros((2 * h, 2 * w))
    up[::2, ::2] = small                           # insert zeros between pixels
    # 3-tap kernel [a, 1, c]: "even" output pixels get weight 1, "odd" ones get a + c.
    # Because a + c != 1 the two phases differ -> a periodic (checkerboard) pattern.
    a, c = rng.uniform(0.3, 0.45), rng.uniform(0.3, 0.45)
    k = np.array([a, 1.0, c])
    k = k / k.sum() * 2
    up = convolve1d(convolve1d(up, k, axis=0, mode="reflect"), k, axis=1, mode="reflect")
    return up


def make_real(rng, photo, size):
    img = _resize(_random_crop(rng, photo), size)
    return img + rng.normal(0, 1.0, img.shape)    # mild sensor noise


def make_fake(rng, photo, size):
    small = _resize(_random_crop(rng, photo), size // 2)
    return transposed_conv_upsample(small, rng) + rng.normal(0, 0.5, (size, size))


def _write_metadata_examples(folder, photo):
    """Three files to demonstrate the metadata baseline (Syllabus 4.1)."""
    os.makedirs(folder, exist_ok=True)
    img = Image.fromarray(np.clip(photo, 0, 255).astype(np.uint8)).resize((256, 256))

    exif = Image.Exif()
    exif[0x010F] = "Canon"                       # Make
    exif[0x0110] = "Canon EOS 200D"              # Model
    exif[0x0132] = "2026:08:12 10:15:00"         # DateTime
    ifd = exif.get_ifd(0x8769)
    ifd[0x829A] = 1 / 250                        # ExposureTime
    ifd[0x829D] = 5.6                            # FNumber
    img.save(os.path.join(folder, "camera_photo_with_exif.jpg"), exif=exif, quality=92)

    from PIL.PngImagePlugin import PngInfo
    info = PngInfo()
    info.add_text("parameters", "a photo of a cat, Steps: 30, Sampler: DPM++ 2M, "
                                "CFG scale: 7, Model: stable-diffusion-v1-5")
    img.save(os.path.join(folder, "stable_diffusion_output.png"), pnginfo=info)

    img.save(os.path.join(folder, "shared_on_whatsapp_no_metadata.jpg"), quality=75)


def build_demo(root="demo_data", img_size=32, n_train=2000, n_test=800, seed=0):
    train_dir, test_dir = os.path.join(root, "train"), os.path.join(root, "test")
    if os.path.isdir(os.path.join(test_dir, "FAKE")):
        print(f"  demo dataset already exists in {root}/")
        return train_dir, test_dir
    rng = np.random.default_rng(seed)
    photos = _source_photos()
    for split, n in ((train_dir, n_train), (test_dir, n_test)):
        for cls, maker in (("REAL", make_real), ("FAKE", make_fake)):
            os.makedirs(os.path.join(split, cls), exist_ok=True)
            for i in range(n):
                img = maker(rng, photos[rng.integers(len(photos))], img_size)
                Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(
                    os.path.join(split, cls, f"{cls.lower()}_{i:05d}.png"))
    _write_metadata_examples(os.path.join(root, "metadata_examples"), photos[0])
    print(f"  demo dataset written to {root}/  ({n_train}+{n_test} images per class)")
    return train_dir, test_dir


if __name__ == "__main__":
    build_demo()
