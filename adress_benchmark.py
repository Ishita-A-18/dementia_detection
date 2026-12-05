"""
ADReSS 2020 benchmark: the same models as the main study, on the official
challenge split (108 training speakers, 48 test speakers, balanced for age
and gender; Luz et al. 2020).

  * cross-validation on the training set: 10 x 10-fold, stratified
    (one transcript per speaker, so no grouping issue)
  * official test set: every model is fitted once on all 108 training
    speakers and evaluated once on the 48 test speakers. No model choice,
    threshold or hyper-parameter is tuned on the test set.

Models are only ever trained on ADReSS training data: the ADReSS test
speakers are also in Pitt, so a Pitt-trained model would have seen them.

Uncertainty on the 48-speaker test set: Wilson 95% interval for accuracy,
bootstrap 95% interval (2000 resamples) for AUC. One test speaker = 2.1
accuracy points.

Usage:
    python adress_benchmark.py
Output: results/adress_benchmark.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from dementia.adress import load_adress
from dementia.data import transcripts_of
from dementia.evaluation import binary_metrics, decision_scores, run_cv
from dementia.features import FEATURE_GROUPS, build_feature_matrix, columns_for
from dementia.fusion import LateFusion, numeric_model, tfidf_model
from dementia.timing import TIMING_FEATURES, build_timing_matrix


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def boot_auc(y, s, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(roc_auc_score(y[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets_dir", default="datasets")
    ap.add_argument("--n_repeats", type=int, default=10)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    out = Path(args.out_dir)

    df = load_adress(args.datasets_dir)
    T = transcripts_of(df)
    print(df.groupby(["split", "label"]).size().rename("speakers").to_string(), "\n")

    txt = build_feature_matrix(T).add_prefix("txt_")
    tim = build_timing_matrix(T)[TIMING_FEATURES].add_prefix("tim_")
    X = pd.concat([txt, tim], axis=1)
    X["text"] = df["text"].values
    txt_all = list(txt.columns)
    txt_plain = ["txt_" + c for c in columns_for([g for g in FEATURE_GROUPS if g != "annotation"])]
    tim_cols = list(tim.columns)

    hand, plain, tfidf, timing = (numeric_model(txt_all), numeric_model(txt_plain),
                                  tfidf_model(), numeric_model(tim_cols))
    models = {
        "Text: handcrafted (29)": hand,
        "Text: handcrafted w/o annotation (20)": plain,
        "Text: TF-IDF": tfidf,
        "Speech: timing (10)": timing,
        "Late: handcrafted + TF-IDF": LateFusion([("h", hand), ("x", tfidf)]),
        "Late: handcrafted + TF-IDF + timing": LateFusion([("h", hand), ("x", tfidf), ("t", timing)]),
        "Late (ASR-feasible): w/o annot. + TF-IDF + timing":
            LateFusion([("p", plain), ("x", tfidf), ("t", timing)]),
    }

    tr = (df["split"] == "train").values
    te = ~tr
    Xtr, Xte = X[tr].reset_index(drop=True), X[te].reset_index(drop=True)
    ytr, yte = df.loc[tr, "label"].values, df.loc[te, "label"].values
    gtr = df.loc[tr, "speaker_id"].values

    rows = []
    print(f"{'Model':<52} {'train CV acc':>13} {'CV AUC':>7} | {'TEST acc':>8} {'95% CI':>13} {'F1':>5} {'AUC':>5} {'95% CI':>13}")
    for name, m in models.items():
        cv = run_cv(name, m, Xtr, ytr, gtr, n_splits=10, n_repeats=args.n_repeats, seed=0).summary()
        fitted = clone(m).fit(Xtr, ytr)
        pred, score = fitted.predict(Xte), decision_scores(fitted, Xte)
        t = binary_metrics(yte, pred, score)
        k = int((pred == yte).sum())
        lo, hi = wilson(k, len(yte))
        alo, ahi = boot_auc(yte, score)
        rows.append({"model": name,
                     "cv_accuracy_mean": cv["accuracy_mean"], "cv_accuracy_std": cv["accuracy_std"],
                     "cv_auc_mean": cv["auc_mean"], "cv_auc_std": cv["auc_std"], "cv_f1_mean": cv["f1_mean"],
                     **{f"test_{k_}": v for k_, v in t.items()},
                     "test_correct": k, "test_n": len(yte),
                     "test_accuracy_ci_lo": lo, "test_accuracy_ci_hi": hi,
                     "test_auc_ci_lo": alo, "test_auc_ci_hi": ahi})
        print(f"{name:<52} {cv['accuracy_mean']:.3f}±{cv['accuracy_std']:.3f} {cv['auc_mean']:7.3f} | "
              f"{t['accuracy']:8.3f} [{lo:.2f},{hi:.2f}] {t['f1']:5.3f} {t['auc']:5.3f} [{alo:.2f},{ahi:.2f}]"
              f"   ({k}/{len(yte)}, sens {t['sensitivity']:.2f}, spec {t['specificity']:.2f})")

    res = pd.DataFrame(rows)
    res.to_csv(out / "adress_benchmark.csv", index=False)
    print(f"\nSaved -> {out / 'adress_benchmark.csv'}")


if __name__ == "__main__":
    main()
