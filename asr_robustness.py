"""
Robustness of text-based dementia detection to (simulated) ASR errors.

Manual CHAT transcripts are converted to plain text (what was spoken) and
then corrupted the way automatic speech recognition would corrupt them:

  * filler removal -- modern ASR (e.g. Whisper) mostly omits "uh"/"um";
                      on by default, disable with --keep_fillers
  * word errors    -- each reference word is, with probability = target WER,
                      substituted (60%), deleted (30%) or followed by an
                      inserted word (10%). Substitutes / insertions are drawn
                      from the corpus unigram distribution.
  * no CHAT codes  -- retracing, pause and error annotations do not exist in
                      ASR output, so only plain-text features are used
                      (POS from NLTK, for both clean and noisy text).

Features are RE-EXTRACTED from the corrupted text. Two settings:
  mismatched -- train on manual transcripts, test on noisy ones
  matched    -- train and test on noisy transcripts (same WER)

This is a simulation. The real test is to transcribe the Pitt audio with an
ASR system and run the same comparison (see README).

Usage:
    python asr_robustness.py [--wer 0 0.1 0.2 0.3 0.4 0.5] [--n_repeats 5]
Output: results/asr_robustness_<cohort>.csv
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from dementia.data import FILLERS, describe, load_corpus, transcripts_of
from dementia.evaluation import run_cv, tabular_models, tfidf_models
from dementia.features import build_text_feature_matrix


def corrupt(utterances, wer, rng, vocab, probs, drop_fillers=True):
    out, n_ref, n_err = [], 0, 0
    for u in utterances:
        words = []
        for w in u.split():
            if drop_fillers and w in FILLERS:
                continue
            n_ref += 1
            if rng.random() < wer:
                n_err += 1
                op = rng.random()
                if op < 0.6:
                    words.append(vocab[rng.choice(len(vocab), p=probs)])
                elif op < 0.9:
                    pass                                    # deletion
                else:
                    words.extend([w, vocab[rng.choice(len(vocab), p=probs)]])
            else:
                words.append(w)
        out.append(" ".join(words))
    return out, (n_err / n_ref if n_ref else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets_dir", default="datasets")
    ap.add_argument("--cohort", default="dementia", choices=["dementia", "ad"])
    ap.add_argument("--wer", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ap.add_argument("--keep_fillers", action="store_true",
                    help="keep fillers in the simulated ASR output")
    ap.add_argument("--n_repeats", type=int, default=5)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)

    df = load_corpus(args.datasets_dir, "Pitt", args.cohort)
    print(describe(df))
    y, groups = df["label"].values, df["speaker_id"].values
    clean_utts = [t.spoken_utterances for t in transcripts_of(df)]

    counts = Counter(w for u in clean_utts for s in u for w in s.split() if w not in FILLERS)
    vocab = list(counts)
    probs = np.array([counts[w] for w in vocab], dtype=float)
    probs /= probs.sum()

    feat_model = tabular_models()["LogReg"]
    text_model = tfidf_models()["TF-IDF + LogReg"]

    X_clean = build_text_feature_matrix(clean_utts).values
    T_clean = np.array([" ".join(u) for u in clean_utts], dtype=object)

    conditions = [("manual transcript (fillers kept)", None)] + [(f"simulated ASR, WER={w:.0%}", w) for w in args.wer]
    rows = []
    for cond, wer in conditions:
        per = {k: [] for k in ["feat_mismatched", "feat_matched", "tfidf_mismatched", "tfidf_matched"]}
        realised = []
        for r in range(args.n_repeats):
            if wer is None:
                X_n, T_n, real = X_clean, T_clean, 0.0
            else:
                rng = np.random.default_rng(1000 + r)
                noisy, real = [], []
                for u in clean_utts:
                    nu, e = corrupt(u, wer, rng, vocab, probs, drop_fillers=not args.keep_fillers)
                    noisy.append(nu)
                    real.append(e)
                real = float(np.mean(real))
                X_n = build_text_feature_matrix(noisy).values
                T_n = np.array([" ".join(u) for u in noisy], dtype=object)
            realised.append(real)
            cv = dict(n_repeats=1, seed=r)
            per["feat_mismatched"].append(run_cv("", feat_model, X_clean, y, groups, X_test=X_n, **cv).per_repeat.iloc[0])
            per["feat_matched"].append(run_cv("", feat_model, X_n, y, groups, **cv).per_repeat.iloc[0])
            per["tfidf_mismatched"].append(run_cv("", text_model, T_clean, y, groups, X_test=T_n, **cv).per_repeat.iloc[0])
            per["tfidf_matched"].append(run_cv("", text_model, T_n, y, groups, **cv).per_repeat.iloc[0])

        for key, vals in per.items():
            v = pd.DataFrame(vals)
            model, setting = key.split("_")
            rows.append({"condition": cond, "target_wer": wer if wer is not None else 0.0,
                         "fillers": "kept" if (wer is None or args.keep_fillers) else "removed",
                         "realised_wer": float(np.mean(realised)),
                         "model": "Handcrafted (text-only) + LogReg" if model == "feat" else "TF-IDF + LogReg",
                         "setting": setting,
                         "accuracy_mean": v.accuracy.mean(), "accuracy_std": v.accuracy.std(ddof=1),
                         "auc_mean": v.auc.mean(), "auc_std": v.auc.std(ddof=1),
                         "f1_mean": v.f1.mean(), "sensitivity_mean": v.sensitivity.mean(),
                         "specificity_mean": v.specificity.mean()})
        last = rows[-4:]
        print(f"{cond:<34} " + "  ".join(f"{r['model'][:6]}/{r['setting'][:5]} AUC {r['auc_mean']:.3f}" for r in last))

    res = pd.DataFrame(rows)
    res.to_csv(out / f"asr_robustness_{args.cohort}.csv", index=False)
    print(f"\nSaved -> {out / f'asr_robustness_{args.cohort}.csv'}")


if __name__ == "__main__":
    main()
