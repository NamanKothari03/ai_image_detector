"""
MAIN SCRIPT - runs the whole project from start to finish.

    python run_project.py --train_dir data/train --test_dir data/test        (CIFAKE layout)
    python run_project.py --data_dir data/my_dataset                          (auto 75/25 split)
    python run_project.py --demo                                              (no download needed)

Pipeline (each step is one file in src/):
    0. metadata_check.py  - baseline: what does the file's metadata say?        (Syllabus 4.1)
    1. data_loader.py     - load images, grayscale, fixed size
    2. fft_features.py    - FFT radial spectrum + 3 summary numbers
    3. dct_features.py    - 8x8 block DCT statistics (like JPEG)                (Syllabus 1.3, 2.2)
    4. train_eval.py      - Logistic Regression / SVM / Random Forest
    5. train_eval.py      - accuracy, precision, recall, F1, ROC-AUC
    6. attacks.py         - JPEG, resize, blur, noise, median, crop             (Syllabus 4.3)
    7. visualize.py       - all figures for the report
Everything is written to the results/ folder.
"""
import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_loader import load_folder
from src.fft_features import extract_fft_features
from src.dct_features import extract_dct_features
from src.train_eval import train_all, evaluate, get_confusion
from src.attacks import ATTACKS, apply_attack
from src.metadata_check import metadata_verdict
from src import visualize as viz


def build_features(images):
    f = extract_fft_features(images)
    d = extract_dct_features(images)
    return {"FFT": f, "DCT": d, "FFT+DCT": np.hstack([f, d])}


def main():
    ap = argparse.ArgumentParser(description="Frequency-domain detection of AI-generated images")
    ap.add_argument("--train_dir"); ap.add_argument("--test_dir")
    ap.add_argument("--data_dir", help="single folder; split 75/25 automatically")
    ap.add_argument("--demo", action="store_true", help="build and use the simulated demo dataset")
    ap.add_argument("--img_size", type=int, default=32)
    ap.add_argument("--max_per_class", type=int, default=5000, help="images per class used for training")
    ap.add_argument("--max_test_per_class", type=int, default=2000)
    ap.add_argument("--robust_n", type=int, default=1000, help="test images used in the attack study")
    ap.add_argument("--metadata_dir", help="optional folder of images to run the metadata baseline on")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    # ---------------------------------------------------------------- data
    if a.demo:
        from make_demo_dataset import build_demo
        a.train_dir, a.test_dir = build_demo("demo_data", img_size=a.img_size)
        a.metadata_dir = a.metadata_dir or os.path.join("demo_data", "metadata_examples")

    print("\n[1] Loading images")
    if a.train_dir and a.test_dir:
        Xtr_img, ytr, classes, _ = load_folder(a.train_dir, a.img_size, a.max_per_class, a.seed)
        Xte_img, yte, classes_te, _ = load_folder(a.test_dir, a.img_size, a.max_test_per_class, a.seed)
        assert classes == classes_te, "train and test folders must have the same class names"
    elif a.data_dir:
        X, y, classes, _ = load_folder(a.data_dir, a.img_size, a.max_per_class, a.seed)
        Xtr_img, Xte_img, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y,
                                                      random_state=a.seed)
    else:
        ap.error("give --train_dir and --test_dir, or --data_dir, or --demo")
    print(f"  train: {len(ytr)} images, test: {len(yte)} images, classes: {classes}")

    # ---------------------------------------------------------------- step 0: metadata baseline
    if a.metadata_dir and os.path.isdir(a.metadata_dir):
        print("\n[0] Metadata baseline")
        lines = []
        for f in sorted(os.listdir(a.metadata_dir)):
            verdict, _ = metadata_verdict(os.path.join(a.metadata_dir, f))
            lines.append(f"{f:40s} -> {verdict}")
            print("  " + lines[-1])
        open(os.path.join(a.out, "metadata_baseline.txt"), "w").write("\n".join(lines) + "\n")

    # ---------------------------------------------------------------- figures of the raw signal
    print("\n[2] Visual frequency analysis")
    viz.plot_examples(Xte_img, yte, classes, a.out)
    viz.plot_average_spectra(Xte_img, yte, classes, a.out)
    viz.plot_radial_profiles(Xte_img, yte, classes, a.out)
    viz.plot_dct_heatmaps(Xte_img, yte, classes, a.out)

    # ---------------------------------------------------------------- features
    print("\n[3] Extracting FFT and DCT features")
    Ftr, Fte = build_features(Xtr_img), build_features(Xte_img)
    n_fft = Ftr["FFT"].shape[1]
    print(f"  FFT features: {n_fft}, DCT features: {Ftr['DCT'].shape[1]}, "
          f"combined: {Ftr['FFT+DCT'].shape[1]}")

    # ---------------------------------------------------------------- train + evaluate
    print("\n[4-5] Training and evaluating classifiers")
    rows, models = train_all({k: (Ftr[k], Fte[k]) for k in Ftr}, ytr, yte, a.seed)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(a.out, "results_table.csv"), index=False, float_format="%.4f")
    viz.plot_model_comparison(rows, a.out)

    best = max(rows, key=lambda r: (r["Accuracy"], r["ROC-AUC"]))
    best_model = models[(best["Features"], best["Model"])]
    _, pred, proba = evaluate(best_model, Fte[best["Features"]], yte)
    viz.plot_confusion_roc(get_confusion(yte, pred), classes, yte, proba,
                           f"Best: {best['Model']} on {best['Features']} features", a.out)
    viz.plot_feature_importance(models[("FFT+DCT", "Random Forest")], n_fft, a.out)

    joblib.dump({"model": best_model, "features": best["Features"], "img_size": a.img_size,
                 "classes": classes}, os.path.join(a.out, "best_model.joblib"))

    # ---------------------------------------------------------------- robustness
    print("\n[6] Robustness against standard attacks")
    rng = np.random.default_rng(a.seed)
    idx = rng.choice(len(yte), min(a.robust_n, len(yte)), replace=False)
    sub_img, sub_y = Xte_img[idx], yte[idx]
    # for each feature set use the classifier that was best on clean data
    chosen = {}
    for fs in Ftr:
        r = max((r for r in rows if r["Features"] == fs), key=lambda r: r["Accuracy"])
        chosen[fs] = r["Model"]
    sub_feats = build_features(sub_img)
    clean_acc = {fs: evaluate(models[(fs, chosen[fs])], sub_feats[fs], sub_y)[0]["Accuracy"]
                 for fs in Ftr}
    rob = []
    for att, (fn, strengths, axis) in ATTACKS.items():
        for s in strengths:
            feats = build_features(apply_attack(sub_img, fn, s))
            for fs in Ftr:
                m, _, _ = evaluate(models[(fs, chosen[fs])], feats[fs], sub_y)
                rob.append({"Attack": att, "Strength": s, "Axis": axis, "Features": fs,
                            "Model": chosen[fs], "Accuracy": m["Accuracy"], "ROC-AUC": m["ROC-AUC"]})
            print(f"  {att:18s} {str(s):>5s}: " +
                  "  ".join(f"{fs}={r['Accuracy']:.3f}" for fs, r in
                            zip(Ftr, rob[-len(Ftr):])))
    pd.DataFrame(rob).drop(columns="Axis").to_csv(os.path.join(a.out, "robustness_table.csv"),
                                                  index=False, float_format="%.4f")
    viz.plot_robustness(rob, clean_acc, a.out, chance=1 / len(classes))

    # ---------------------------------------------------------------- plain-language summary
    worst = min(rob, key=lambda r: r["Accuracy"])
    summary = [
        "RESULT SUMMARY",
        "==============",
        f"Classes: {classes}   train={len(ytr)}  test={len(yte)}  image size={a.img_size}",
        "",
        "Accuracy of every feature set / classifier (test set):",
        table.pivot(index="Features", columns="Model", values="Accuracy").round(3).to_string(),
        "",
        f"BEST: {best['Model']} on {best['Features']} features -> accuracy {best['Accuracy']:.3f}, "
        f"F1 {best['F1']:.3f}, ROC-AUC {best['ROC-AUC']:.3f}",
        "",
        "Robustness (accuracy of the best model per feature set after each attack):",
        pd.DataFrame(rob).pivot_table(index=["Attack", "Strength"], columns="Features",
                                      values="Accuracy").round(3).to_string(),
        "",
        f"Hardest attack: {worst['Attack']} ({worst['Axis']} = {worst['Strength']}) "
        f"-> accuracy fell to {worst['Accuracy']:.3f} for {worst['Features']} features.",
        f"Total run time: {time.time() - t0:.0f} s",
    ]
    open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(summary) + "\n")
    json.dump({"classes": classes, "best": best}, open(os.path.join(a.out, "best.json"), "w"), indent=2)
    print("\n" + "\n".join(summary))


if __name__ == "__main__":
    main()
