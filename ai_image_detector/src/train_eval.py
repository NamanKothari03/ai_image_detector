"""
STEPS 4-5 - CLASSIFIERS AND EVALUATION
======================================
The feature vectors (FFT, DCT, or both joined together) go into standard
machine-learning classifiers. We use three, from simplest to most flexible:

  Logistic Regression - draws one straight boundary (a weighted sum of features).
                        Very easy to explain; a good baseline.
  SVM (RBF kernel)    - finds the widest-margin boundary; the kernel allows curved boundaries.
  Random Forest       - many decision trees vote; also tells us which features matter most.

Every model is wrapped in a Pipeline with StandardScaler, which rescales every feature
to mean 0 / std 1 so that no feature dominates just because its numbers are bigger.

Metrics (label 1 = AI-generated is the "positive" class):
  Accuracy  - % of images classified correctly
  Precision - of the images we called AI, how many really were AI
  Recall    - of the real AI images, how many we caught
  F1        - balance of precision and recall
  ROC-AUC   - quality of the score over all thresholds (0.5 = guessing, 1.0 = perfect)
"""
import warnings
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)

warnings.filterwarnings("ignore", category=FutureWarning)   # newer sklearn deprecation notices


def make_models(seed=0):
    return {
        "Logistic Regression": make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=3000, C=1.0)),
        "SVM (RBF)": make_pipeline(StandardScaler(),
                                   SVC(kernel="rbf", C=10, gamma="scale", probability=True,
                                       random_state=seed)),
        "Random Forest": make_pipeline(StandardScaler(),
                                       RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                              random_state=seed)),
    }


def evaluate(model, X, y):
    """Return a dict of metrics. Works for 2 classes (binary) and >2 (source attribution)."""
    pred = model.predict(X)
    proba = model.predict_proba(X)
    binary = proba.shape[1] == 2
    avg = "binary" if binary else "macro"
    out = {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, average=avg, zero_division=0),
        "Recall": recall_score(y, pred, average=avg, zero_division=0),
        "F1": f1_score(y, pred, average=avg, zero_division=0),
    }
    try:
        out["ROC-AUC"] = (roc_auc_score(y, proba[:, 1]) if binary
                          else roc_auc_score(y, proba, multi_class="ovr"))
    except ValueError:              # e.g. only one class present after an attack subset
        out["ROC-AUC"] = float("nan")
    return out, pred, proba


def train_all(feature_sets, y_train, y_test, seed=0):
    """
    feature_sets = {"FFT": (Xtr, Xte), "DCT": (Xtr, Xte), "FFT+DCT": (Xtr, Xte)}
    Trains every model on every feature set. Returns results table + fitted models.
    """
    rows, fitted = [], {}
    for fs_name, (Xtr, Xte) in feature_sets.items():
        for m_name, model in make_models(seed).items():
            model.fit(Xtr, y_train)
            metrics, _, _ = evaluate(model, Xte, y_test)
            rows.append({"Features": fs_name, "Model": m_name, **metrics})
            fitted[(fs_name, m_name)] = model
            print(f"  {fs_name:8s} | {m_name:20s} | acc={metrics['Accuracy']:.3f} "
                  f"F1={metrics['F1']:.3f} AUC={metrics['ROC-AUC']:.3f}")
    return rows, fitted


def get_confusion(y, pred):
    return confusion_matrix(y, pred)
