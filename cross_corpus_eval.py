"""
Cross-corpus generalisation: train on Pitt, test on Lu.

Of the corpora in datasets/, only Lu is comparable to Pitt: English,
Cookie Theft picture description, dementia vs. control. The others use
different tasks (Delaware: Cinderella/Rockwell/..., MCI vs control),
different diagnoses (Baycrest-PPA, DePaul, Hopkins: aphasia) or have no
diagnostic labels (WLS, VAS), so they cannot test the same classifier.

To keep features comparable across corpora, POS tags come from NLTK for
both corpora (the %mor tiers may have been produced differently).
Lu is small (54 speakers), so its results carry wide uncertainty; a
bootstrap 95% CI over Lu speakers is reported.

Usage:
    python cross_corpus_eval.py [--cohort dementia|ad]
Output: results/cross_corpus_<cohort>.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from dementia.data import describe, load_corpus, transcripts_of
from dementia.evaluation import binary_metrics, decision_scores, run_cv, tabular_models, tfidf_models
from dementia.features import FEATURE_GROUPS, build_feature_matrix, columns_for


def bootstrap_auc_ci(y, s, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(roc_auc_score(y[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets_dir", default="datasets")
    ap.add_argument("--cohort", default="dementia", choices=["dementia", "ad"])
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)

    pitt = load_corpus(args.datasets_dir, "Pitt", args.cohort)
    lu = load_corpus(args.datasets_dir, "Lu", args.cohort)
    print("Pitt: " + describe(pitt))
    print("Lu:   " + describe(lu))

    # Annotation codes are left out: transcription conventions differ by site.
    cols = columns_for([g for g in FEATURE_GROUPS if g != "annotation"])
    Fp = build_feature_matrix(transcripts_of(pitt), pos_source="nltk", annotation=False)[cols].values
    Fl = build_feature_matrix(transcripts_of(lu), pos_source="nltk", annotation=False)[cols].values
    yp, yl = pitt["label"].values, lu["label"].values

    setups = {
        "Handcrafted (no annotation) + LogReg": (tabular_models()["LogReg"], Fp, Fl),
        "TF-IDF + LogReg": (tfidf_models()["TF-IDF + LogReg"], pitt["text"].values, lu["text"].values),
    }
    rows = []
    for name, (model, Xp, Xl) in setups.items():
        m = clone(model).fit(Xp, yp)
        s = decision_scores(m, Xl)
        met = binary_metrics(yl, m.predict(Xl), s)
        lo, hi = bootstrap_auc_ci(yl, s)
        rows.append({"model": name, "train": "Pitt", "test": "Lu", **met, "auc_ci_low": lo, "auc_ci_high": hi})
        print(f"\nPitt -> Lu  {name:<38} acc {met['accuracy']:.3f}  AUC {met['auc']:.3f} "
              f"(95% CI {lo:.2f}-{hi:.2f})  sens {met['sensitivity']:.3f}  spec {met['specificity']:.3f}")

        # Reference: within-Lu CV (each Lu file is a different speaker)
        res = run_cv(name, model, Xl, yl, lu["speaker_id"].values, n_repeats=10, seed=0)
        s2 = res.summary()
        rows.append({"model": name, "train": "Lu (CV)", "test": "Lu (CV)",
                     **{k: s2[f"{k}_mean"] for k in ["accuracy", "balanced_accuracy", "sensitivity",
                                                     "specificity", "precision", "f1", "auc"]}})
        print(f"Lu CV       {name:<38} acc {s2['accuracy_mean']:.3f}  AUC {s2['auc_mean']:.3f}")

    pd.DataFrame(rows).to_csv(out / f"cross_corpus_{args.cohort}.csv", index=False)
    print(f"\nSaved -> {out / f'cross_corpus_{args.cohort}.csv'}")


if __name__ == "__main__":
    main()
