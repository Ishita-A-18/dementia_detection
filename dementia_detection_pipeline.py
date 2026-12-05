"""
Dementia detection from Cookie Theft picture descriptions (Pitt corpus).

Main experiment: handcrafted linguistic features and TF-IDF text baselines,
evaluated with repeated, stratified, speaker-grouped 5-fold cross-validation.

Data: read directly from datasets/Pitt/{Dementia,Control}/cookie/*.cha,
participant (PAR) speech only. Positive class = dementia.

Usage
-----
    python dementia_detection_pipeline.py                     # all dementia vs control
    python dementia_detection_pipeline.py --cohort ad         # probable/possible AD vs control
    python dementia_detection_pipeline.py --n_repeats 3       # quicker run

Text only. For text + speech (timing / acoustic) see multimodal_fusion.py.

Outputs (in --out_dir, default results/):
    features_<cohort>.csv            feature matrix + metadata
    main_results_<cohort>.csv        mean / std of every metric per model
    main_results_<cohort>_per_repeat.csv
    oof_predictions_<cohort>.csv     out-of-fold scores (averaged over repeats) for error analysis
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from dementia.data import describe, load_corpus, transcripts_of
from dementia.evaluation import (majority_baseline, per_repeat_table, results_table,
                                 run_cv, tabular_models, tfidf_models)
from dementia.features import FEATURE_GROUPS, build_feature_matrix, columns_for


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets_dir", default="datasets")
    ap.add_argument("--corpus", default="Pitt")
    ap.add_argument("--cohort", default="dementia", choices=["dementia", "ad"])
    ap.add_argument("--pos_source", default="mor", choices=["mor", "nltk"],
                    help="POS tags from the CHAT %%mor tier or from NLTK")
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--n_repeats", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)

    df = load_corpus(args.datasets_dir, args.corpus, args.cohort)
    print(f"[{args.corpus}, cohort={args.cohort}] " + describe(df))

    feats = build_feature_matrix(transcripts_of(df), pos_source=args.pos_source)

    meta = df[["id", "speaker_id", "label", "diagnosis", "age", "sex"]]
    pd.concat([meta, feats], axis=1).to_csv(out / f"features_{args.cohort}.csv", index=False)

    y, groups = df["label"].values, df["speaker_id"].values
    cv = dict(n_splits=args.n_splits, n_repeats=args.n_repeats, seed=args.seed)

    # Feature sets: everything; everything a speech recogniser could in
    # principle provide (no transcriber annotation codes); length alone.
    no_annot = columns_for([g for g in FEATURE_GROUPS if g != "annotation"])
    feature_sets = {
        "all handcrafted": list(feats.columns),
        "handcrafted w/o annotation": no_annot,
    }

    results = [majority_baseline(y, groups, **cv)]
    results.append(run_cv("Length only (n_words) + LogReg", tabular_models()["LogReg"],
                          feats[["n_words"]].values, y, groups, **cv))
    print("\n" + results[0].short() + "\n" + results[1].short())

    for fs_name, cols in feature_sets.items():
        X = feats[cols].values
        for name, model in tabular_models().items():
            res = run_cv(f"{name} [{fs_name}]", model, X, y, groups, **cv)
            results.append(res)
            print(res.short())

    texts = df["text"].values
    for name, model in tfidf_models().items():
        res = run_cv(name, model, texts, y, groups, **cv)
        results.append(res)
        print(res.short())

    table = results_table(results)
    table.to_csv(out / f"main_results_{args.cohort}.csv", index=False)
    per_repeat_table(results).to_csv(out / f"main_results_{args.cohort}_per_repeat.csv", index=False)

    oof = meta.copy()
    for r in results[1:]:
        oof[r.name] = np.nanmean(r.oof_scores, axis=0)
    oof.to_csv(out / f"oof_predictions_{args.cohort}.csv", index=False)

    best = table.iloc[2:].sort_values("auc_mean", ascending=False).iloc[0]
    print(f"\nBest by AUC: {best['model']}  AUC {best['auc_mean']:.3f}+/-{best['auc_std']:.3f}, "
          f"accuracy {best['accuracy_mean']:.3f}+/-{best['accuracy_std']:.3f}")
    print(f"Saved results to {out}/")


if __name__ == "__main__":
    main()
