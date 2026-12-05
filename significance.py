"""
Significance tests for the key model comparisons.

Every model is re-run on the SAME repeated speaker-grouped folds as the
other scripts (10 x 5-fold, seed 0), then each pair (A vs B) is tested in
two ways:

  1. Corrected repeated k-fold t-test (Nadeau & Bengio 2003; Bouckaert &
     Frank 2004). The 50 per-fold differences are not independent (training
     sets overlap), so the variance is inflated:
         t = mean(d) / sqrt((1/(k*r) + n_test/n_train) * var(d)),  df = k*r - 1
     Done for AUC and accuracy.
  2. Speaker-level cluster bootstrap of the AUC difference, on each model's
     out-of-fold scores averaged over the 10 repeats. Speakers (not
     transcripts) are resampled, so repeated visits stay together.

p-values are Holm-corrected within each cohort and test.

Comparisons with audio (acoustic, wav2vec2) are run on the 549 transcripts
that have a recording, using the cached audio features
(results/audio_<kind>_<cohort>.csv, from multimodal_fusion.py).

Usage:
    python significance.py [--cohort ad] [--n_boot 2000]
Output: results/significance_<cohort>.csv
        results/oof_predictions_significance_<cohort>.csv (per transcript, for ROC
        figures; git-ignored because it lists participants)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from dementia.data import load_corpus, transcripts_of
from dementia.evaluation import cv_splits, run_cv
from dementia.features import FEATURE_GROUPS, build_feature_matrix, columns_for
from dementia.fusion import LateFusion, numeric_model, tfidf_model
from dementia.timing import TIMING_FEATURES, build_timing_matrix

K, R = 5, 10

# (label, model A, model B, subset): is A better than B?
COMPARISONS = [
    ("TF-IDF vs handcrafted (29)", "Text: TF-IDF", "Text: handcrafted (29)", "all"),
    ("Handcrafted: with vs without annotation codes", "Text: handcrafted (29)",
     "Text: handcrafted w/o annotation (20)", "all"),
    ("Fusion (hand + TF-IDF + timing) vs TF-IDF", "Late: handcrafted + TF-IDF + timing", "Text: TF-IDF", "all"),
    ("Fusion: adding timing to hand + TF-IDF", "Late: handcrafted + TF-IDF + timing",
     "Late: handcrafted + TF-IDF", "all"),
    ("Fusion: full vs ASR-feasible (no annotation)", "Late: handcrafted + TF-IDF + timing",
     "Late (ASR-feasible): w/o annot. + TF-IDF + timing", "all"),
    ("Timing alone vs acoustic alone", "Speech: timing (10)", "Speech: acoustic (52)", "audio"),
    ("wav2vec2 alone vs acoustic alone", "Speech: wav2vec2", "Speech: acoustic (52)", "audio"),
    ("Fusion: adding acoustic", "Late: handcrafted + TF-IDF + timing + acoustic",
     "Late: handcrafted + TF-IDF + timing", "audio"),
    ("Fusion: adding acoustic + wav2vec2", "Late: all text + timing + acoustic + wav2vec2",
     "Late: handcrafted + TF-IDF + timing", "audio"),
]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def per_fold(res, y, groups):
    """Per-fold AUC and accuracy from a CVResult (folds regenerated with the same seed)."""
    rows = []
    for r, tr, te in cv_splits(y, groups, K, R, seed=0):
        s, p = res.oof_scores[r, te], res.oof_pred[r, te]
        rows.append({"repeat": r, "n_tr": len(tr), "n_te": len(te),
                     "auc": roc_auc_score(y[te], s), "accuracy": float(np.mean(p == y[te]))})
    return pd.DataFrame(rows)


def corrected_ttest(a, b, metric):
    d = a[metric].values - b[metric].values
    ratio = (a.n_te / a.n_tr).mean()
    var = d.var(ddof=1)
    se = np.sqrt((1 / len(d) + ratio) * var)
    t = d.mean() / se if se > 0 else 0.0
    p = 2 * stats.t.sf(abs(t), df=len(d) - 1)
    return d.mean(), t, p


def zscore_mean(res):
    """Average out-of-fold scores over repeats (z-scored per repeat, so
    decision functions on different scales can be averaged)."""
    s = res.oof_scores
    s = (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-12)
    return s.mean(axis=0)


def cluster_bootstrap(sa, sb, y, groups, n_boot, rng):
    speakers = np.unique(groups)
    idx_of = {g: np.flatnonzero(groups == g) for g in speakers}
    obs = roc_auc_score(y, sa) - roc_auc_score(y, sb)
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(speakers, len(speakers), replace=True)
        idx = np.concatenate([idx_of[g] for g in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y[idx], sa[idx]) - roc_auc_score(y[idx], sb[idx]))
    diffs = np.array(diffs)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, lo, hi, min(max(p, 1 / len(diffs)), 1.0)


def build(df, T, cohort, out, with_audio):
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
    keep = np.ones(len(df), bool)
    if with_audio:
        blocks = {}
        for kind, prefix in [("acoustic", "aud_"), ("wav2vec2", "emb_")]:
            cache = out / f"audio_{kind}_{cohort}.csv"
            if not cache.exists():
                raise SystemExit(f"{cache} missing: run multimodal_fusion.py --audio_dir ... --wav2vec2 first")
            a = pd.read_csv(cache).set_index("id").reindex(df["id"]).reset_index(drop=True)
            blocks[kind] = a.add_prefix(prefix)
            keep &= a.notna().any(axis=1).values
        X = pd.concat([X] + list(blocks.values()), axis=1)
        aud_cols, emb_cols = list(blocks["acoustic"].columns), list(blocks["wav2vec2"].columns)
        acoustic, w2v = numeric_model(aud_cols, C=0.1), numeric_model(emb_cols, C=0.01)
        models.update({
            "Speech: acoustic (52)": acoustic,
            "Speech: wav2vec2": w2v,
            "Late: handcrafted + TF-IDF + timing + acoustic":
                LateFusion([("h", hand), ("x", tfidf), ("t", timing), ("a", acoustic)]),
            "Late: all text + timing + acoustic + wav2vec2":
                LateFusion([("h", hand), ("x", tfidf), ("t", timing), ("a", acoustic), ("w", w2v)]),
        })
    return X[keep].reset_index(drop=True), df[keep].reset_index(drop=True), models


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets_dir", default="datasets")
    ap.add_argument("--cohort", default="dementia", choices=["dementia", "ad"])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    out = Path(args.out_dir)
    rng = np.random.default_rng(0)

    df = load_corpus(args.datasets_dir, "Pitt", args.cohort)
    T = transcripts_of(df)

    rows, oof = [], {}
    for subset in ["all", "audio"]:
        X, d, models = build(df, T, args.cohort, out, with_audio=(subset == "audio"))
        y, groups = d["label"].values, d["speaker_id"].values
        needed = {m for _, a, b, s in COMPARISONS if s == subset for m in (a, b)}
        print(f"\n[{subset}] {len(d)} transcripts, {len(needed)} models")
        res = {name: run_cv(name, models[name], X, y, groups, K, R, seed=0) for name in needed}
        folds = {name: per_fold(r, y, groups) for name, r in res.items()}
        mean_scores = {name: zscore_mean(r) for name, r in res.items()}
        if subset == "all":
            oof = pd.DataFrame({"id": d["id"], "speaker_id": d["speaker_id"], "label": y, **mean_scores})
        for label, a, b, s in COMPARISONS:
            if s != subset:
                continue
            dauc, t_auc, p_auc = corrected_ttest(folds[a], folds[b], "auc")
            dacc, t_acc, p_acc = corrected_ttest(folds[a], folds[b], "accuracy")
            obs, lo, hi, p_boot = cluster_bootstrap(mean_scores[a], mean_scores[b], y, groups, args.n_boot, rng)
            rows.append({"comparison": label, "model_a": a, "model_b": b, "n_transcripts": len(d),
                         "auc_a": res[a].per_repeat.auc.mean(), "auc_b": res[b].per_repeat.auc.mean(),
                         "delta_auc": dauc, "t_auc": t_auc, "p_auc": p_auc,
                         "delta_acc": dacc, "t_acc": t_acc, "p_acc": p_acc,
                         "boot_delta_auc": obs, "boot_ci_lo": lo, "boot_ci_hi": hi, "p_boot": p_boot})

    tab = pd.DataFrame(rows)
    for col in ["p_auc", "p_acc", "p_boot"]:
        tab[col + "_holm"] = holm(tab[col])
    tab.to_csv(out / f"significance_{args.cohort}.csv", index=False)
    oof.to_csv(out / f"oof_predictions_significance_{args.cohort}.csv", index=False)

    print(f"\nCohort: {args.cohort}  (corrected t-test over {K * R} folds; speaker bootstrap, {args.n_boot} resamples; Holm)")
    for _, r in tab.iterrows():
        print(f"  {r.comparison:<48} dAUC {r.delta_auc:+.3f}  p={r.p_auc:.3f} (Holm {r.p_auc_holm:.3f})  "
              f"dAcc {r.delta_acc:+.3f} p={r.p_acc:.3f}  "
              f"boot {r.boot_delta_auc:+.3f} [{r.boot_ci_lo:+.3f},{r.boot_ci_hi:+.3f}] p={r.p_boot:.3f} (Holm {r.p_boot_holm:.3f})")
    print(f"Saved -> {out / f'significance_{args.cohort}.csv'}")


if __name__ == "__main__":
    main()
