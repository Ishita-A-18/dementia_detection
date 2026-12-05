"""
Real ASR: transcribe the Pitt Cookie Theft recordings with Whisper and
measure how much text-based dementia detection loses.

This is the real-ASR counterpart of the simulation in asr_robustness.py.

Transcription
  Each participant (PAR) utterance is cut out of the recording with the CHAT
  time-stamps and transcribed on its own with faster-whisper (CPU, int8).
  The investigator is never transcribed. Using the human time-stamps means
  speaker segmentation is still "oracle": only the words come from the ASR.
  Utterances without a time-stamp (~7%) are dropped from BOTH the ASR and
  the manual reference, so the comparison uses exactly the same speech.
  Results are cached in results/asr_whisper_<model>[_fillers].jsonl, so an
  interrupted run resumes where it stopped.

  --filler_prompt adds an initial prompt full of fillers ("Umm, uh, ...").
  Whisper normally omits fillers; the prompt is a known trick to keep them.

Evaluation (same repeated speaker-grouped 5-fold CV as everywhere else)
  * WER of the ASR against the manual transcript (fillers kept / removed)
  * handcrafted text features (no annotation codes, NLTK POS) and TF-IDF on
      manual   -- manual text of the same timed utterances (reference)
      matched  -- train and test on ASR text
      mismatch -- train on manual text, test on ASR text
  * late fusion of ASR text + speech timing: the "fully automatic" system
    (apart from speaker segmentation)

Usage:
    python asr_whisper.py --audio_dir pitt_audio --limit 3        # quick test
    python asr_whisper.py --audio_dir pitt_audio [--model small.en] [--filler_prompt]
    python asr_whisper.py --audio_dir pitt_audio --cohort ad       # reuses the cache
Output: results/asr_whisper_<cohort>_<model>[_fillers].csv  (+ _wer.csv per transcript)
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dementia.audio import SR, find_audio, load_audio
from dementia.data import FILLERS, describe, load_corpus, spoken_words, transcripts_of
from dementia.evaluation import run_cv
from dementia.features import build_text_feature_matrix
from dementia.fusion import LateFusion, numeric_model, tfidf_model
from dementia.timing import TIMING_FEATURES, build_timing_matrix

FILLER_PROMPT = "Umm, let me think like, hmm... Okay, uh, here's what I'm, like, seeing. Um, the, uh, the boy is..."


# --------------------------------------------------------------------------
# Transcription
# --------------------------------------------------------------------------

def utterance_clips(y, times, pad_s=0.1, min_s=0.2):
    """One clip per timed PAR utterance, keyed by utterance index."""
    clips, n = {}, len(y)
    for i, span in enumerate(times):
        if not span:
            continue
        a = max(int((span[0] / 1000 - pad_s) * SR), 0)
        b = min(int((span[1] / 1000 + pad_s) * SR), n)
        clips[i] = y[a:b] if b - a >= int(min_s * SR) else None
    return clips


def transcribe_clip(model, clip, prompt, beam_size=5):
    if clip is None:
        return ""
    segments, _ = model.transcribe(
        clip.astype(np.float32), language="en", beam_size=beam_size,
        condition_on_previous_text=False, without_timestamps=True,
        initial_prompt=prompt, vad_filter=False)
    return " ".join(s.text.strip() for s in segments)


def normalise(text):
    """ASR text -> the same lowercase word list as the manual reference."""
    return spoken_words(text.replace("-", " "))


def transcribe_all(df, T, audio_dir, cache, model_name, prompt, limit=None, beam_size=5, threads=0):
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done[rec["id"]] = rec
    todo = [(sid, path, label, t) for (sid, path, label), t
            in zip(df[["id", "path", "label"]].itertuples(index=False), T) if sid not in done]
    if limit is not None:
        todo = todo[:max(limit - len(done), 0)]
    if not todo:
        return done

    from faster_whisper import WhisperModel
    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=threads or (os.cpu_count() or 4))
    print(f"Transcribing {len(todo)} recordings with faster-whisper {model_name} "
          f"({len(done)} cached){' with filler prompt' if prompt else ''}")
    t0, audio_s = time.time(), 0.0
    with cache.open("a", encoding="utf-8") as fh:
        for k, (sid, path, label, t) in enumerate(todo, 1):
            a = find_audio(audio_dir, path, label)
            if a is None:
                continue
            clips = utterance_clips(load_audio(a), t.times)
            utts = {i: transcribe_clip(model, c, prompt, beam_size) for i, c in clips.items()}
            audio_s += sum(len(c) for c in clips.values() if c is not None) / SR
            rec = {"id": sid, "utterances": {str(i): u for i, u in utts.items()}}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done[sid] = rec
            if k % 10 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"  {k}/{len(todo)}  {audio_s / 60:.0f} min of speech in {el / 60:.1f} min "
                      f"(x{audio_s / max(el, 1e-9):.1f} real time, ~{el / k * (len(todo) - k) / 60:.0f} min left)")
    return done


# --------------------------------------------------------------------------
# WER
# --------------------------------------------------------------------------

def edit_distance(ref, hyp):
    d = np.arange(len(hyp) + 1)
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return int(d[-1])


def wer_counts(ref_utts, hyp_utts, drop_fillers):
    err = n = 0
    for r, h in zip(ref_utts, hyp_utts):
        r, h = r.split(), h.split()
        if drop_fillers:
            r = [w for w in r if w not in FILLERS]
            h = [w for w in h if w not in FILLERS]
        err += edit_distance(r, h)
        n += len(r)
    return err, n


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets_dir", default="datasets")
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--cohort", default="dementia", choices=["dementia", "ad"])
    ap.add_argument("--model", default="small.en", help="faster-whisper model (tiny.en ... medium.en, large-v3)")
    ap.add_argument("--beam_size", type=int, default=5, help="1 = greedy (faster)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = all cores)")
    ap.add_argument("--filler_prompt", action="store_true", help="prompt Whisper to keep fillers")
    ap.add_argument("--limit", type=int, default=None, help="transcribe only this many recordings (test)")
    ap.add_argument("--n_repeats", type=int, default=10)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    tag = args.model.replace("/", "-") + ("_fillers" if args.filler_prompt else "")

    df = load_corpus(args.datasets_dir, "Pitt", args.cohort)
    T = transcripts_of(df)
    print(describe(df))

    asr = transcribe_all(df, T, args.audio_dir, out / f"asr_whisper_{tag}.jsonl", args.model,
                         FILLER_PROMPT if args.filler_prompt else None, args.limit,
                         args.beam_size, args.threads)

    # aligned manual / ASR utterance lists, timed utterances only
    keep, manual, hyp, wer_rows = [], [], [], []
    for k, (sid, t) in enumerate(zip(df["id"], T)):
        if sid not in asr:
            continue
        idx = sorted(int(i) for i in asr[sid]["utterances"])
        ref_u = [t.spoken_utterances[i] for i in idx]
        hyp_u = [" ".join(normalise(asr[sid]["utterances"][str(i)])) for i in idx]
        keep.append(k)
        manual.append(ref_u)
        hyp.append(hyp_u)
        e1, n1 = wer_counts(ref_u, hyp_u, drop_fillers=False)
        e2, n2 = wer_counts(ref_u, hyp_u, drop_fillers=True)
        wer_rows.append({"id": sid, "label": df["label"].iloc[k], "ref_words": n1,
                         "wer": e1 / max(n1, 1), "wer_no_fillers": e2 / max(n2, 1),
                         "ref_fillers": n1 - n2,
                         "hyp_fillers": sum(w in FILLERS for u in hyp_u for w in u.split())})
    wer = pd.DataFrame(wer_rows)
    wer.to_csv(out / f"asr_whisper_{args.cohort}_{tag}_wer.csv", index=False)

    def pooled(d, col):
        return (d[col] * d.ref_words).sum() / d.ref_words.sum()

    print(f"\nASR on {len(wer)} transcripts, {wer.ref_words.sum()} reference words")
    for name, d in [("all", wer), ("dementia", wer[wer.label == 1]), ("control", wer[wer.label == 0])]:
        print(f"  WER {name:<9} {pooled(d, 'wer'):.3f}   without fillers {pooled(d, 'wer_no_fillers'):.3f}")
    print(f"  fillers: {wer.ref_fillers.sum()} in reference, {wer.hyp_fillers.sum()} in ASR output")

    if len(wer) < 50:
        print("\nFewer than 50 transcripts transcribed -- skipping classification.")
        return

    d = df.iloc[keep].reset_index(drop=True)
    y, groups = d["label"].values, d["speaker_id"].values
    print(f"\nClassification on {len(d)} transcripts ({y.sum()} dementia / {(1 - y).sum()} control)")

    def block(utts, prefix):
        X = build_text_feature_matrix(utts).add_prefix(prefix)
        X["text"] = [" ".join(u) for u in utts]
        return X

    Xm, Xa = block(manual, "f_"), block(hyp, "f_")
    tim = build_timing_matrix([T[k] for k in keep])[TIMING_FEATURES].add_prefix("tim_").reset_index(drop=True)
    Xm, Xa = pd.concat([Xm, tim], axis=1), pd.concat([Xa, tim], axis=1)
    fcols = [c for c in Xm.columns if c.startswith("f_")]
    tcols = list(tim.columns)

    feat, tfidf, timing = numeric_model(fcols), tfidf_model(), numeric_model(tcols)
    models = {
        "Handcrafted, text-only (20)": feat,
        "TF-IDF": tfidf,
        "Late: handcrafted + TF-IDF": LateFusion([("h", feat), ("x", tfidf)]),
        "Late: handcrafted + TF-IDF + timing": LateFusion([("h", feat), ("x", tfidf), ("t", timing)]),
    }
    rows = []
    cv = dict(n_repeats=args.n_repeats)
    for name, m in models.items():
        for setting, X, X_test in [("manual", Xm, None), ("asr_matched", Xa, None), ("asr_mismatched", Xm, Xa)]:
            r = run_cv(f"{name} [{setting}]", m, X, y, groups, X_test=X_test, **cv)
            print(r.short())
            rows.append({**r.summary(), "model": name, "setting": setting})
    timing_only = run_cv("Speech timing alone", timing, Xm, y, groups, **cv)
    print(timing_only.short())
    rows.append({**timing_only.summary(), "model": "Speech timing alone", "setting": "-"})

    res = pd.DataFrame(rows)
    res.insert(2, "wer", pooled(wer, "wer"))
    res.insert(3, "wer_no_fillers", pooled(wer, "wer_no_fillers"))
    res.to_csv(out / f"asr_whisper_{args.cohort}_{tag}.csv", index=False)
    print(f"\nSaved -> {out / f'asr_whisper_{args.cohort}_{tag}.csv'}")


if __name__ == "__main__":
    main()
