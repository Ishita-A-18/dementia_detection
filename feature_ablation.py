"""
Feature analysis for the handcrafted linguistic features.

Three complementary analyses (all on Pitt Cookie Theft, PAR speech only):

1. Univariate group differences -- per feature, dementia vs control,
   Mann-Whitney U test with rank-biserial effect size and Benjamini-Hochberg
   FDR correction. Uses ONE transcript per speaker (the earliest visit) so
   the samples are independent.
2. Group ablation -- repeated speaker-grouped CV with each feature group
   removed, and with each group alone. Same folds for every condition, so
   differences are paired; reported as mean +/- std over repeats.
3. Permutation importance -- inside every CV test fold, how much AUC drops
   when one feature is shuffled. Averaged over all folds and repeats.

Usage:
    python feature_ablation.py [--cohort dementia|ad] [--n_repeats 10]
Outputs (results/): feature_stats_<cohort>.csv, group_ablation_<cohort>.csv,
                    permutation_importance_<cohort>.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.inspection import permutation_importance

from dementia.data import describe, load_corpus, transcripts_of
from dementia.evaluation import run_cv, tabular_models
from dementia.features import FEATURE_GROUPS, build_feature_matrix, columns_for


def bh_fdr(p):
    p = np.asarray(p)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def univariate_stats(df, feats):
    first = df.assign(_visit=df["id"].str.split("-").str[-1]).sort_values(["speaker_id", "_visit"])
    idx = first.drop_duplicates("speaker_id").index
    y = df.loc[idx, "label"].values
    rows = []
    for g, cols in FEATURE_GROUPS.items():
        for c in cols:
            x = feats.loc[idx, c].values
            a, b = x[y == 1], x[y == 0]
            u, p = mannwhitneyu(a, b, alternative="two-sided")
            rows.append({"feature": c, "group": g,
                         "dementia_mean": a.mean(), "dementia_sd": a.std(ddof=1),
                         "control_mean": b.mean(), "control_sd": b.std(ddof=1),
                         # rank-biserial r: >0 means higher in dementia
                         "effect_r": 2 * u / (len(a) * len(b)) - 1, "p": p})
    out = pd.DataFrame(rows)
    out["q_fdr"] = bh_fdr(out["p"])
    print(f"\nUnivariate tests on {len(idx)} speakers (first visit each): "
          f"{(out.q_fdr < 0.05).sum()}/{len(out)} features differ at FDR q<0.05")
    return out.sort_values("p")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets_dir", default="datasets")
    ap.add_argument("--cohort", default="dementia", choices=["dementia", "ad"])
    ap.add_argument("--model", default="LogReg", choices=list(tabular_models()))
    ap.add_argument("--n_repeats", type=int, default=10)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)

    df = load_corpus(args.datasets_dir, "Pitt", args.cohort)
    print(describe(df))
    feats = build_feature_matrix(transcripts_of(df))
    y, groups = df["label"].values, df["speaker_id"].values
    model = tabular_models()[args.model]
    cv = dict(n_repeats=args.n_repeats, seed=0)

    # 1. Univariate
    stats = univariate_stats(df, feats)
    stats.to_csv(out / f"feature_stats_{args.cohort}.csv", index=False)
    print(stats.head(12)[["feature", "dementia_mean", "control_mean", "effect_r", "q_fdr"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # 2. Group ablation (+ permutation importance collected on the full model)
    all_cols = list(feats.columns)
    perm = []

    def collect(r, m, X_te, y_te):
        pi = permutation_importance(m, X_te, y_te, scoring="roc_auc", n_repeats=5, random_state=r)
        perm.append(pi.importances_mean)

    full = run_cv("all features", model, feats[all_cols].values, y, groups, **cv,
                  fold_callback=collect)
    rows = []

    def record(condition, res, n_features):
        d_auc = res.per_repeat["auc"].values - full.per_repeat["auc"].values
        d_acc = res.per_repeat["accuracy"].values - full.per_repeat["accuracy"].values
        rows.append({"condition": condition, "n_features": n_features,
                     "auc_mean": res.per_repeat["auc"].mean(), "auc_std": res.per_repeat["auc"].std(),
                     "accuracy_mean": res.per_repeat["accuracy"].mean(),
                     "accuracy_std": res.per_repeat["accuracy"].std(),
                     "delta_auc_vs_full": d_auc.mean(), "delta_auc_std": d_auc.std(ddof=1),
                     "delta_acc_vs_full": d_acc.mean(), "delta_acc_std": d_acc.std(ddof=1)})
        print(f"  {condition:<28} AUC {rows[-1]['auc_mean']:.3f}  "
              f"dAUC {rows[-1]['delta_auc_vs_full']:+.3f} +/- {rows[-1]['delta_auc_std']:.3f}")

    print(f"\nGroup ablation ({args.model}, {args.n_repeats}x grouped 5-fold CV)")
    record("all features", full, len(all_cols))
    for g in FEATURE_GROUPS:
        cols = [c for c in all_cols if c not in FEATURE_GROUPS[g]]
        record(f"without {g}", run_cv(g, model, feats[cols].values, y, groups, **cv), len(cols))
    for g in FEATURE_GROUPS:
        cols = columns_for([g])
        record(f"only {g}", run_cv(g, model, feats[cols].values, y, groups, **cv), len(cols))
    pd.DataFrame(rows).to_csv(out / f"group_ablation_{args.cohort}.csv", index=False)

    # 3. Permutation importance
    P = np.vstack(perm)
    imp = pd.DataFrame({"feature": all_cols, "auc_drop_mean": P.mean(0), "auc_drop_std": P.std(0, ddof=1)})
    imp["group"] = imp["feature"].map({c: g for g, cs in FEATURE_GROUPS.items() for c in cs})
    imp = imp.sort_values("auc_drop_mean", ascending=False)
    imp.to_csv(out / f"permutation_importance_{args.cohort}.csv", index=False)
    print("\nPermutation importance (AUC drop when shuffled, mean over all test folds):")
    print(imp.head(10).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
