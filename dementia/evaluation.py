"""Model definitions and leakage-safe evaluation.

All evaluation is repeated, stratified, speaker-grouped k-fold CV:
  * grouped  -- every transcript of a speaker is in the same fold, so the
                model is never tested on a person it was trained on;
  * repeated -- the CV is rerun with different shuffles and results are
                reported as mean +- std over repeats, so small differences
                between models can be judged against split-to-split noise.
The positive class is always 1 = dementia, so sensitivity / precision / F1
refer to detecting dementia.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

METRICS = ["accuracy", "balanced_accuracy", "sensitivity", "specificity",
           "precision", "f1", "auc"]


def tabular_models() -> dict:
    """Classifiers for handcrafted features (all with standardisation)."""
    def pipe(clf):
        return Pipeline([("scale", StandardScaler()), ("clf", clf)])
    return {
        "LogReg": pipe(LogisticRegression(max_iter=5000, class_weight="balanced")),
        "SVM-RBF": pipe(SVC(kernel="rbf", class_weight="balanced")),
        "RandomForest": Pipeline([("clf", RandomForestClassifier(
            n_estimators=500, class_weight="balanced", random_state=0, n_jobs=-1))]),
    }


def tfidf_models() -> dict:
    def vec():
        return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    return {
        "TF-IDF + LogReg": Pipeline([("tfidf", vec()), ("clf", LogisticRegression(
            max_iter=5000, class_weight="balanced", C=10))]),
        "TF-IDF + LinearSVM": Pipeline([("tfidf", vec()), ("clf", LinearSVC(
            class_weight="balanced", C=0.5))]),
    }


def _take(X, idx):
    if isinstance(X, (pd.DataFrame, pd.Series)):
        return X.iloc[idx]
    return np.asarray(X, dtype=object if not isinstance(X, np.ndarray) else None)[idx]


def decision_scores(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return model.decision_function(X)


def binary_metrics(y, pred, score) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "sensitivity": recall_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "auc": roc_auc_score(y, score) if len(np.unique(y)) == 2 else float("nan"),
    }


def cv_splits(y, groups, n_splits=5, n_repeats=10, seed=0):
    """Yield (repeat, train_idx, test_idx). Same seed -> same splits, so
    different models / feature sets are compared on identical folds."""
    y = np.asarray(y)
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for tr, te in cv.split(np.zeros(len(y)), y, groups):
            yield r, tr, te


class CVResult:
    def __init__(self, name, per_repeat: pd.DataFrame, oof_scores: np.ndarray,
                 oof_pred: np.ndarray):
        self.name = name
        self.per_repeat = per_repeat          # one row per repeat
        self.oof_scores = oof_scores          # (n_repeats, n_samples)
        self.oof_pred = oof_pred

    def summary(self) -> dict:
        out = {"model": self.name}
        for m in METRICS:
            out[f"{m}_mean"] = self.per_repeat[m].mean()
            out[f"{m}_std"] = self.per_repeat[m].std(ddof=1) if len(self.per_repeat) > 1 else 0.0
        return out

    def short(self) -> str:
        s = self.summary()
        return (f"{self.name:<34} acc {s['accuracy_mean']:.3f}+/-{s['accuracy_std']:.3f}  "
                f"bal-acc {s['balanced_accuracy_mean']:.3f}  "
                f"sens {s['sensitivity_mean']:.3f}  spec {s['specificity_mean']:.3f}  "
                f"F1 {s['f1_mean']:.3f}  AUC {s['auc_mean']:.3f}+/-{s['auc_std']:.3f}")


def run_cv(name, model, X, y, groups, n_splits=5, n_repeats=10, seed=0,
           X_test=None, fold_callback=None) -> CVResult:
    """Repeated grouped CV.

    X_test: optional alternative representation of the same samples used
        only at test time (e.g. ASR-corrupted text) -- train on X, test on
        X_test. Defaults to X.
    fold_callback(repeat, fitted_model, X_te, y_te): optional hook, e.g. for
        permutation importance.
    """
    y = np.asarray(y)
    X_test = X if X_test is None else X_test
    n = len(y)
    scores = np.full((n_repeats, n), np.nan)
    preds = np.full((n_repeats, n), -1)
    for r, tr, te in cv_splits(y, groups, n_splits, n_repeats, seed):
        m = clone(model)
        m.fit(_take(X, tr), y[tr])
        X_te = _take(X_test, te)
        preds[r, te] = m.predict(X_te)
        scores[r, te] = decision_scores(m, X_te)
        if fold_callback is not None:
            fold_callback(r, m, X_te, y[te])
    rows = [binary_metrics(y, preds[r], scores[r]) for r in range(n_repeats)]
    return CVResult(name, pd.DataFrame(rows), scores, preds)


def majority_baseline(y, groups, n_splits=5, n_repeats=10, seed=0) -> CVResult:
    from sklearn.dummy import DummyClassifier
    X = np.zeros((len(y), 1))
    return run_cv("Majority class", DummyClassifier(strategy="most_frequent"),
                  X, y, groups, n_splits, n_repeats, seed)


def results_table(results: list) -> pd.DataFrame:
    return pd.DataFrame([r.summary() for r in results])


def per_repeat_table(results: list) -> pd.DataFrame:
    frames = []
    for r in results:
        df = r.per_repeat.copy()
        df.insert(0, "repeat", range(len(df)))
        df.insert(0, "model", r.name)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
