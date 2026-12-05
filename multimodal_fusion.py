"""
Text + speech (multimodal) dementia detection on Pitt Cookie Theft.

Modalities
  text      handcrafted linguistic features (29; or 20 without transcriber
            annotation codes) and TF-IDF n-grams
  timing    speech-timing features from the CHAT utterance time-stamps:
            speech rate, pauses between utterances, response latency,
            speaking ratio (no audio needed; dementia/timing.py)
  acoustic  prosody / voice / spectral features from the recordings, PAR
            speech only (needs --audio_dir; dementia/audio.py)
  wav2vec2  self-supervised speech embeddings (needs --audio_dir and --wav2vec2)

Every model, unimodal or fused, is evaluated with the same repeated
speaker-grouped CV folds. With audio, all models are restricted to the
transcripts that have a recording, so the comparison stays like-for-like.
Fusion gains are reported as paired differences against the best single
modality.

Usage
    python multimodal_fusion.py                                   # text + timing
    python multimodal_fusion.py --audio_dir path/to/Pitt-audio    # + acoustic
    python multimodal_fusion.py --audio_dir ... --wav2vec2        # + wav2vec2
    python multimodal_fusion.py --audio_dir ... --acoustic egemaps   # needs `pip install opensmile`
Output: results/multimodal_<cohort>[ _audio].csv (+ _per_repeat.csv)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from dementia.data import describe, load_corpus, transcripts_of
from dementia.evaluation import per_repeat_table, results_table, run_cv
from dementia.features import FEATURE_GROUPS, build_feature_matrix, columns_for
from dementia.fusion import LateFusion, early_fusion, numeric_model, tfidf_model
from dementia.timing import TIMING_FEATURES, build_timing_matrix


def speech_feature_stats(d, F, cols):
    """Dementia vs control per speech feature: first visit per speaker,
    Mann-Whitney U, rank-biserial r (>0 = higher in dementia), BH-FDR."""
    from scipy.stats import mannwhitneyu
    from feature_ablation import bh_fdr
    first = d.assign(_v=d["id"].str.split("-").str[-1]).sort_values(["speaker_id", "_v"])
    idx = first.drop_duplicates("speaker_id").index
    y = d.loc[idx, "label"].values
    rows = []
    for c in cols:
        x = F.loc[idx, c].values
        a, b = x[(y == 1) & ~np.isnan(x)], x[(y == 0) & ~np.isnan(x)]
        u, p = mannwhitneyu(a, b, alternative="two-sided")
        rows.append({"feature": c, "dementia_median": np.median(a), "control_median": np.median(b),
                     "effect_r": 2 * u / (len(a) * len(b)) - 1, "p": p, "n_speakers": len(a) + len(b)})
    out = pd.DataFrame(rows)
    out["q_fdr"] = bh_fdr(out["p"])
    return out.sort_values("p")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets_dir", default="datasets")
    ap.add_argument("--cohort", default="dementia", choices=["dementia", "ad"])
    ap.add_argument("--audio_dir", default=None)
    ap.add_argument("--acoustic", default="acoustic", choices=["acoustic", "egemaps"])
    ap.add_argument("--wav2vec2", action="store_true")
    ap.add_argument("--n_repeats", type=int, default=10)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)

    df = load_corpus(args.datasets_dir, "Pitt", args.cohort)
    T = transcripts_of(df)
    print(describe(df))

    txt = build_feature_matrix(T).add_prefix("txt_")
    tim = build_timing_matrix(T)[TIMING_FEATURES].add_prefix("tim_")
    blocks = [txt, tim]
    txt_all = list(txt.columns)
    txt_plain = ["txt_" + c for c in columns_for([g for g in FEATURE_GROUPS if g != "annotation"])]
    tim_cols = list(tim.columns)
    aud_cols, emb_cols = [], []

    keep = np.ones(len(df), bool)
    if args.audio_dir:
        from dementia.audio import build_audio_matrix
        aud = build_audio_matrix(df, T, args.audio_dir, kind=args.acoustic,
                                 cache=out / f"audio_{args.acoustic}_{args.cohort}.csv").add_prefix("aud_")
        aud_cols = list(aud.columns)
        blocks.append(aud)
        keep &= aud.notna().any(axis=1).values
        if args.wav2vec2:
            emb = build_audio_matrix(df, T, args.audio_dir, kind="wav2vec2",
                                     cache=out / f"audio_wav2vec2_{args.cohort}.csv").add_prefix("emb_")
            emb_cols = list(emb.columns)
            blocks.append(emb)
            keep &= emb.notna().any(axis=1).values
        if keep.sum() < 50:
            raise SystemExit(f"Only {keep.sum()} transcripts have audio features -- check --audio_dir")

    X = pd.concat(blocks, axis=1)
    X["text"] = df["text"].values
    X, d = X[keep].reset_index(drop=True), df[keep].reset_index(drop=True)
    if not keep.all():
        print(f"Restricting every model to the {keep.sum()} transcripts with audio:\n" + describe(d))
    y, groups = d["label"].values, d["speaker_id"].values

    tag = f"{args.cohort}_audio" if args.audio_dir else args.cohort
    stats = speech_feature_stats(d, X, tim_cols + aud_cols)
    stats.to_csv(out / f"speech_feature_stats_{tag}.csv", index=False)
    print("\nSpeech features, dementia vs control (first visit per speaker):")
    print(stats.head(12).to_string(index=False, float_format=lambda v: f"{v:.3g}") + "\n")

    hand, plain, tfidf, timing = (numeric_model(txt_all), numeric_model(txt_plain),
                                  tfidf_model(), numeric_model(tim_cols))
    models = {
        "Text: handcrafted (29)": hand,
        "Text: handcrafted w/o annotation (20)": plain,
        "Text: TF-IDF": tfidf,
        "Speech: timing (10)": timing,
    }
    unimodal = list(models)
    if aud_cols:
        acoustic = numeric_model(aud_cols, C=0.1)
        models[f"Speech: acoustic ({len(aud_cols)})"] = acoustic
        unimodal.append(f"Speech: acoustic ({len(aud_cols)})")
    if emb_cols:
        w2v = numeric_model(emb_cols, C=0.01)
        models["Speech: wav2vec2"] = w2v
        unimodal.append("Speech: wav2vec2")

    models.update({
        "Early: handcrafted + timing": early_fusion(txt_all + tim_cols),
        "Late: handcrafted + timing": LateFusion([("h", hand), ("t", timing)]),
        "Late: TF-IDF + timing": LateFusion([("x", tfidf), ("t", timing)]),
        "Late: handcrafted + TF-IDF": LateFusion([("h", hand), ("x", tfidf)]),
        "Late: handcrafted + TF-IDF + timing": LateFusion([("h", hand), ("x", tfidf), ("t", timing)]),
        # everything obtainable from a recording + ASR (no CHAT annotation)
        "Late (ASR-feasible): handcrafted w/o annot. + TF-IDF + timing":
            LateFusion([("p", plain), ("x", tfidf), ("t", timing)]),
    })
    if aud_cols:
        models["Early: handcrafted + timing + acoustic"] = early_fusion(txt_all + tim_cols + aud_cols, C=0.1)
        models["Late: handcrafted + TF-IDF + timing + acoustic"] = LateFusion(
            [("h", hand), ("x", tfidf), ("t", timing), ("a", acoustic)])
        models["Late (ASR-feasible): w/o annot. + TF-IDF + timing + acoustic"] = LateFusion(
            [("p", plain), ("x", tfidf), ("t", timing), ("a", acoustic)])
    if emb_cols:
        models["Late: all text + timing + acoustic + wav2vec2"] = LateFusion(
            [("h", hand), ("x", tfidf), ("t", timing)] + ([("a", acoustic)] if aud_cols else []) + [("w", w2v)])

    results = {}
    for name, m in models.items():
        results[name] = run_cv(name, m, X, y, groups, n_repeats=args.n_repeats, seed=0)
        print(results[name].short())

    table = results_table(list(results.values()))
    best_uni = max(unimodal, key=lambda k: results[k].per_repeat["auc"].mean())
    base = results[best_uni].per_repeat
    table["delta_auc_vs_best_unimodal"] = [(r.per_repeat["auc"] - base["auc"]).mean() for r in results.values()]
    table["delta_auc_std"] = [(r.per_repeat["auc"] - base["auc"]).std(ddof=1) for r in results.values()]
    table["delta_acc_vs_best_unimodal"] = [(r.per_repeat["accuracy"] - base["accuracy"]).mean()
                                           for r in results.values()]
    table["n_transcripts"] = len(y)

    table.to_csv(out / f"multimodal_{tag}.csv", index=False)
    per_repeat_table(list(results.values())).to_csv(out / f"multimodal_{tag}_per_repeat.csv", index=False)
    pd.concat([d[["id", "speaker_id", "label", "diagnosis"]], X.drop(columns="text")], axis=1) \
        .to_csv(out / f"multimodal_features_{tag}.csv", index=False)

    print(f"\nBest single modality: {best_uni}. Paired AUC gain of each fusion over it:")
    for name, row in table.set_index("model").iterrows():
        if name not in unimodal:
            print(f"  {name:<62} dAUC {row['delta_auc_vs_best_unimodal']:+.3f} +/- {row['delta_auc_std']:.3f}  "
                  f"dAcc {row['delta_acc_vs_best_unimodal']:+.3f}")
    print(f"Saved -> {out / f'multimodal_{tag}.csv'}")


if __name__ == "__main__":
    main()
