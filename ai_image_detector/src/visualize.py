"""
All figures for the report. Every function saves one PNG into the results folder.
Colour rules: REAL is always blue, AI-generated always orange; spectra use a single-hue
(light -> dark blue) scale; "difference" maps use blue <-> red with grey = no difference.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from sklearn.metrics import roc_curve

from .fft_features import log_magnitude_spectrum, radial_profile
from .dct_features import average_dct_energy

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e1e0d9"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f7fbff", "#cde2fb", "#86b6ef",
                                                     "#2a78d6", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec",
                                                "#f19a99", "#b52f2f"])

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 130,
    "savefig.bbox": "tight", "legend.frameon": False,
})


def _save(fig, out_dir, name):
    path = os.path.join(out_dir, name)
    fig.savefig(path)
    plt.close(fig)
    print("  saved", path)
    return path


def plot_examples(images, labels, classes, out_dir, n=4, seed=0):
    """Fig 1: a few images of each class with their FFT spectrum underneath."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2 * len(classes), n, figsize=(2.1 * n, 2.2 * 2 * len(classes)))
    for c, cls in enumerate(classes):
        idx = rng.choice(np.where(labels == c)[0], n, replace=False)
        for j, i in enumerate(idx):
            a_img, a_spec = axes[2 * c, j], axes[2 * c + 1, j]
            a_img.imshow(images[i], cmap="gray", vmin=0, vmax=255)
            a_spec.imshow(log_magnitude_spectrum(images[i]), cmap=SEQ)
            for a in (a_img, a_spec):
                a.set_xticks([]); a.set_yticks([]); a.grid(False)
            if j == 0:
                a_img.set_ylabel(f"{cls}\nimage", color=INK)
                a_spec.set_ylabel(f"{cls}\nFFT spectrum", color=INK)
    fig.suptitle("Example images and their log-magnitude FFT spectra", color=INK)
    return _save(fig, out_dir, "fig1_examples_and_spectra.png")


def plot_average_spectra(images, labels, classes, out_dir):
    """Fig 2: average spectrum of each class (+ difference AI - Real for 2 classes)."""
    means = [np.mean([log_magnitude_spectrum(im) for im in images[labels == c]], axis=0)
             for c in range(len(classes))]
    ncols = len(classes) + (1 if len(classes) == 2 else 0)
    fig, axes = plt.subplots(1, ncols, figsize=(3.6 * ncols, 3.6))
    vmin, vmax = min(m.min() for m in means), max(m.max() for m in means)
    for c, cls in enumerate(classes):
        im = axes[c].imshow(means[c], cmap=SEQ, vmin=vmin, vmax=vmax)
        axes[c].set_title(f"Average spectrum: {cls}")
    fig.colorbar(im, ax=axes[:len(classes)], shrink=0.8, label="log(1+|F|)")
    if len(classes) == 2:
        d = means[1] - means[0]
        lim = np.abs(d).max()
        im2 = axes[2].imshow(d, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim))
        axes[2].set_title(f"Difference ({classes[1]} - {classes[0]})")
        fig.colorbar(im2, ax=axes[2], shrink=0.8, label="red = more energy in AI")
    for a in axes:
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    return _save(fig, out_dir, "fig2_average_spectra.png")


def plot_radial_profiles(images, labels, classes, out_dir):
    """Fig 3: energy vs frequency (radial profile), mean +- std per class."""
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for c, cls in enumerate(classes):
        P = np.stack([radial_profile(log_magnitude_spectrum(im)) for im in images[labels == c]])
        m, s = P.mean(0), P.std(0)
        f = np.arange(len(m)) / (2 * len(m))          # normalised frequency 0 .. 0.5
        ax.plot(f, m, color=SERIES[c], lw=2, label=cls)
        ax.fill_between(f, m - s, m + s, color=SERIES[c], alpha=0.15, lw=0)
    ax.set_xlabel("Spatial frequency (cycles / pixel)   low  ->  high")
    ax.set_ylabel("Average log energy")
    ax.set_title("Radial (azimuthal) FFT profile - shaded band = +-1 std")
    ax.legend()
    return _save(fig, out_dir, "fig3_radial_profile.png")


def plot_dct_heatmaps(images, labels, classes, out_dir):
    """Fig 4: average 8x8 DCT energy per class (+ difference)."""
    E = [average_dct_energy(images[labels == c]) for c in range(len(classes))]
    ncols = len(classes) + (1 if len(classes) == 2 else 0)
    fig, axes = plt.subplots(1, ncols, figsize=(3.4 * ncols, 3.4))
    vmin, vmax = min(e.min() for e in E), max(e.max() for e in E)
    for c, cls in enumerate(classes):
        im = axes[c].imshow(E[c], cmap=SEQ, vmin=vmin, vmax=vmax)
        axes[c].set_title(f"8x8 DCT energy: {cls}")
    fig.colorbar(im, ax=axes[:len(classes)], shrink=0.8, label="log(1+|coef|)")
    if len(classes) == 2:
        d = E[1] - E[0]
        lim = np.abs(d).max()
        im2 = axes[2].imshow(d, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim))
        axes[2].set_title("Difference (AI - Real)")
        fig.colorbar(im2, ax=axes[2], shrink=0.8)
    for a in axes:
        a.set_xticks(range(8)); a.set_yticks(range(8)); a.grid(False)
        a.set_xlabel("horizontal freq ->"); a.set_ylabel("vertical freq ->")
    return _save(fig, out_dir, "fig4_dct_heatmaps.png")


def plot_model_comparison(rows, out_dir, metric="Accuracy"):
    """Fig 5: grouped bars - feature set x classifier."""
    fsets = list(dict.fromkeys(r["Features"] for r in rows))
    models = list(dict.fromkeys(r["Model"] for r in rows))
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.8 / len(models)
    x = np.arange(len(fsets))
    for k, m in enumerate(models):
        vals = [next(r[metric] for r in rows if r["Features"] == f and r["Model"] == m) for f in fsets]
        bars = ax.bar(x + (k - (len(models) - 1) / 2) * w, vals, w * 0.92,
                      color=SERIES[k], label=m)
        best = int(np.argmax(vals))
        ax.text(bars[best].get_x() + bars[best].get_width() / 2, vals[best] + 0.01,
                f"{vals[best]:.2f}", ha="center", fontsize=8, color=INK)
    lo = min(r[metric] for r in rows)
    ax.set_ylim(max(0, lo - 0.1), 1.02)
    ax.set_xticks(x); ax.set_xticklabels(fsets)
    ax.set_ylabel(f"Test {metric}")
    ax.set_title(f"Test {metric} by feature set and classifier")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", visible=False)
    return _save(fig, out_dir, "fig5_model_comparison.png")


def plot_confusion_roc(cm, classes, y_true, proba, title, out_dir):
    """Fig 6: confusion matrix (+ ROC curve when binary) of the best model."""
    binary = len(classes) == 2
    fig, axes = plt.subplots(1, 2 if binary else 1, figsize=(9 if binary else 4.5, 4))
    ax = axes[0] if binary else axes
    ax.imshow(cm, cmap=SEQ)
    ax.grid(False)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else INK, fontsize=11)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion matrix")
    if binary:
        fpr, tpr, _ = roc_curve(y_true, proba[:, 1])
        axes[1].plot(fpr, tpr, color=SERIES[0], lw=2, label="model")
        axes[1].plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="random guess")
        axes[1].set_xlabel("False positive rate (real called AI)")
        axes[1].set_ylabel("True positive rate (AI caught)")
        axes[1].set_title("ROC curve")
        axes[1].legend(loc="lower right")
    fig.suptitle(title, color=INK)
    return _save(fig, out_dir, "fig6_confusion_roc.png")


def plot_robustness(rob_rows, clean_acc, out_dir, chance=0.5):
    """Fig 7: one small panel per attack, accuracy vs attack strength."""
    attacks = list(dict.fromkeys(r["Attack"] for r in rob_rows))
    fsets = list(dict.fromkeys(r["Features"] for r in rob_rows))
    ncol = 3
    nrow = int(np.ceil(len(attacks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow), squeeze=False)
    for a_i, att in enumerate(attacks):
        ax = axes[a_i // ncol, a_i % ncol]
        for k, fs in enumerate(fsets):
            rr = [r for r in rob_rows if r["Attack"] == att and r["Features"] == fs]
            xs = ["clean"] + [str(r["Strength"]) for r in rr]
            ys = [clean_acc[fs]] + [r["Accuracy"] for r in rr]
            ax.plot(xs, ys, marker="o", ms=5, lw=2, color=SERIES[k], label=fs)
        ax.axhline(chance, color=MUTED, lw=1, ls="--")
        ax.set_ylim(max(0, chance - 0.2), 1.02)
        ax.set_title(att)
        ax.set_xlabel(rr[0]["Axis"] if rr else "")
        ax.set_ylabel("Accuracy")
        if a_i == 0:
            ax.legend(fontsize=8, loc="lower left")
    for j in range(len(attacks), nrow * ncol):
        axes[j // ncol, j % ncol].axis("off")
    fig.suptitle("Robustness: accuracy after standard attacks (dashed line = random guessing)", color=INK)
    fig.tight_layout()
    return _save(fig, out_dir, "fig7_robustness.png")


def plot_feature_importance(rf_pipeline, n_fft, out_dir):
    """Fig 8: which frequencies the Random Forest relied on (FFT rings + DCT 8x8 map)."""
    imp = rf_pipeline[-1].feature_importances_
    fft_imp = imp[:n_fft]
    dct_imp = imp[n_fft:]
    n_rings = n_fft - 3
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    names = [f"r{i}" for i in range(n_rings)] + ["H/L", "slope", "peak"]
    axes[0].bar(range(n_fft), fft_imp, color=[SERIES[0]] * n_rings + [SERIES[1]] * 3, width=0.8)
    step = max(1, n_rings // 8)
    ticks = list(range(0, n_rings, step)) + [n_fft - 3, n_fft - 2, n_fft - 1]
    axes[0].set_xticks(ticks)
    axes[0].set_xticklabels([names[i] for i in ticks], fontsize=8, rotation=45)
    axes[0].set_xlabel("FFT ring (r0 = lowest frequency)  |  orange = summary stats")
    axes[0].set_ylabel("Importance")
    axes[0].set_title("FFT feature importance")
    axes[0].grid(axis="x", visible=False)
    dct_map = (dct_imp[:64] + dct_imp[64:128]).reshape(8, 8)
    im = axes[1].imshow(dct_map, cmap=SEQ)
    axes[1].grid(False)
    axes[1].set_title("DCT importance (8x8 grid)")
    axes[1].set_xlabel("horizontal freq ->"); axes[1].set_ylabel("vertical freq ->")
    fig.colorbar(im, ax=axes[1], shrink=0.8)
    fig.suptitle("What the Random Forest looked at (FFT+DCT model)", color=INK, y=1.04)
    return _save(fig, out_dir, "fig8_feature_importance.png")
