"""Multimodal models: one pipeline per modality, early and late fusion.

All models take a single DataFrame X holding every modality's columns
(prefixes: txt_ handcrafted text, tim_ timing, aud_ acoustic, emb_ audio
embeddings) plus a raw "text" column for TF-IDF, so every model can be
evaluated by evaluation.run_cv on identical folds.

  early fusion -- concatenate the feature blocks, one classifier
  late fusion  -- one classifier per modality, average their predicted
                  probabilities (equal weights, so nothing is tuned on test data)
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _lr(C=1.0):
    return LogisticRegression(max_iter=5000, class_weight="balanced", C=C)


def _numeric(cols, pca=None):
    steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if pca:
        steps.append(("pca", PCA(n_components=pca, random_state=0)))
    return Pipeline(steps)


def _tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)


def numeric_model(cols, C=1.0, pca=None) -> Pipeline:
    """Logistic regression on one block of numeric columns."""
    return Pipeline([("cols", ColumnTransformer([("num", _numeric(cols, pca), list(cols))])),
                     ("clf", _lr(C))])


def tfidf_model(C=10.0) -> Pipeline:
    return Pipeline([("cols", ColumnTransformer([("tfidf", _tfidf(), "text")])), ("clf", _lr(C))])


def early_fusion(numeric_cols, with_tfidf=False, C=1.0) -> Pipeline:
    parts = [("num", _numeric(numeric_cols), list(numeric_cols))]
    if with_tfidf:
        parts.append(("tfidf", _tfidf(), "text"))
    return Pipeline([("cols", ColumnTransformer(parts)), ("clf", _lr(C))])


class LateFusion(BaseEstimator, ClassifierMixin):
    """Average the dementia probabilities of several fitted pipelines."""

    def __init__(self, estimators=()):
        self.estimators = estimators

    def fit(self, X, y):
        self.fitted_ = [(name, clone(est).fit(X, y)) for name, est in self.estimators]
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        p = np.mean([est.predict_proba(X)[:, 1] for _, est in self.fitted_], axis=0)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
