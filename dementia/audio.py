"""Acoustic features from DementiaBank recordings (participant speech only).

The Pitt recordings contain both the participant and the investigator. The
CHAT time-stamps say exactly when the participant (PAR) is speaking, so the
recording is cut to the PAR utterances before any feature is computed.

Two feature sets:
  * "acoustic"  -- interpretable prosodic / voice / spectral statistics
                   (librosa; or the standard eGeMAPSv02 set if the
                   `opensmile` package is installed, use kind="egemaps")
  * "wav2vec2"  -- self-supervised speech embeddings (facebook/wav2vec2-base,
                   mean-pooled last hidden layer), via `transformers`

Expected layout (as downloaded from the DementiaBank media server), e.g.:
    <audio_dir>/Dementia/cookie/003-0.mp3     <audio_dir>/Control/cookie/002-0.mp3
    (or without the cookie/ level; .mp3, .wav, .flac and .m4a are accepted)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

AUDIO_EXTENSIONS = (".mp3", ".wav", ".flac", ".m4a")
SR = 16000


def find_audio(audio_dir, transcript_path, label) -> Path | None:
    folder = "Dementia" if label == 1 else "Control"
    stem = Path(transcript_path).stem
    for sub in (Path(folder) / "cookie", Path(folder), Path(".")):
        for ext in AUDIO_EXTENSIONS:
            p = Path(audio_dir) / sub / f"{stem}{ext}"
            if p.exists():
                return p
    return None


def load_audio(path) -> np.ndarray:
    import librosa
    import soundfile as sf
    try:
        y, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    except Exception:
        y, _ = librosa.load(str(path), sr=SR, mono=True)    # needs ffmpeg for some formats
    return y


def participant_segments(y, times, pad_s=0.1) -> list:
    """Cut the PAR utterances out of the recording (time-stamps in ms)."""
    segs, n = [], len(y)
    for span in times:
        if not span:
            continue
        a = max(int((span[0] / 1000 - pad_s) * SR), 0)
        b = min(int((span[1] / 1000 + pad_s) * SR), n)
        if b - a > int(0.2 * SR):
            segs.append(y[a:b])
    return segs


# --------------------------------------------------------------------------
# Interpretable acoustic features
# --------------------------------------------------------------------------

def acoustic_features(segments) -> dict:
    import librosa

    y = np.concatenate(segments)
    feats = {}

    # Pauses *inside* utterances (complements the between-utterance timing
    # features from the time-stamps): silent stretches >= 250 ms.
    n_pause, pause_time, speech_time = 0, 0.0, 0.0
    for seg in segments:
        iv = librosa.effects.split(seg, top_db=35, frame_length=1024, hop_length=256)
        speech_time += sum(e - s for s, e in iv) / SR
        gaps = [(iv[i + 1][0] - iv[i][1]) / SR for i in range(len(iv) - 1)]
        long = [g for g in gaps if g >= 0.25]
        n_pause += len(long)
        pause_time += sum(long)
    total = len(y) / SR
    feats["intra_pause_rate_per_min"] = n_pause / (total / 60)
    feats["intra_pause_ratio"] = pause_time / total
    feats["voiced_ratio"] = speech_time / total

    # Pitch (YIN; fast and adequate for summary statistics)
    f0 = librosa.yin(y, fmin=65, fmax=400, sr=SR, frame_length=1024)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    voiced = rms[: len(f0)] > np.percentile(rms, 40) if len(rms) >= len(f0) else np.ones_like(f0, bool)
    f0v = f0[voiced[: len(f0)]]
    semis = 12 * np.log2(f0v / 55.0) if len(f0v) else np.array([0.0])
    feats.update({
        "f0_mean_st": float(np.mean(semis)),
        "f0_sd_st": float(np.std(semis)),
        "f0_range_st": float(np.percentile(semis, 95) - np.percentile(semis, 5)),
        "intensity_mean_db": float(np.mean(20 * np.log10(rms + 1e-8))),
        "intensity_sd_db": float(np.std(20 * np.log10(rms + 1e-8))),
    })

    # Spectral envelope / voice quality proxies
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))
    feats.update({
        "spectral_centroid": float(librosa.feature.spectral_centroid(S=S, sr=SR).mean()),
        "spectral_bandwidth": float(librosa.feature.spectral_bandwidth(S=S, sr=SR).mean()),
        "spectral_flatness": float(librosa.feature.spectral_flatness(S=S).mean()),
        "spectral_rolloff": float(librosa.feature.spectral_rolloff(S=S, sr=SR).mean()),
        "zcr": float(librosa.feature.zero_crossing_rate(y, frame_length=1024, hop_length=256).mean()),
    })
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13, n_fft=1024, hop_length=256)
    d = librosa.feature.delta(mfcc)
    for i in range(13):
        feats[f"mfcc{i + 1}_mean"] = float(mfcc[i].mean())
        feats[f"mfcc{i + 1}_sd"] = float(mfcc[i].std())
        feats[f"dmfcc{i + 1}_sd"] = float(d[i].std())
    return feats


def egemaps_features(segments) -> dict:
    import opensmile
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.Functionals)
    return smile.process_signal(np.concatenate(segments), SR).iloc[0].to_dict()


# --------------------------------------------------------------------------
# wav2vec2 embeddings
# --------------------------------------------------------------------------

_W2V = {}


def wav2vec2_embedding(segments, model_name="facebook/wav2vec2-base", chunk_s=15.0) -> np.ndarray:
    import torch
    from transformers import AutoFeatureExtractor, AutoModel
    if model_name not in _W2V:
        _W2V[model_name] = (AutoFeatureExtractor.from_pretrained(model_name),
                            AutoModel.from_pretrained(model_name).eval())
    fe, model = _W2V[model_name]
    y = np.concatenate(segments)
    step = int(chunk_s * SR)
    vecs, weights = [], []
    with torch.no_grad():
        for i in range(0, len(y), step):
            chunk = y[i:i + step]
            if len(chunk) < int(0.5 * SR):
                continue
            inp = fe(chunk, sampling_rate=SR, return_tensors="pt")
            h = model(**inp).last_hidden_state[0]          # (frames, 768)
            vecs.append(h.mean(0).numpy())
            weights.append(len(chunk))
    return np.average(np.vstack(vecs), axis=0, weights=weights)


# --------------------------------------------------------------------------
# Batch extraction with caching
# --------------------------------------------------------------------------

def build_audio_matrix(df, transcripts, audio_dir, kind="acoustic", cache=None) -> pd.DataFrame:
    """One row per transcript (NaN where no audio). kind: acoustic | egemaps | wav2vec2.
    Rows are cached by transcript id so interrupted runs resume."""
    cache = Path(cache) if cache else None
    done = pd.read_csv(cache).set_index("id") if cache and cache.exists() else pd.DataFrame()
    rows, n_found, new = {}, 0, 0
    for (sid, path, label), t in zip(df[["id", "path", "label"]].itertuples(index=False), transcripts):
        if sid in done.index:
            rows[sid] = done.loc[sid].to_dict()
            n_found += 1
            continue
        a = find_audio(audio_dir, path, label)
        if a is None:
            continue
        n_found += 1
        try:
            segs = participant_segments(load_audio(a), t.times)
            if not segs:
                raise ValueError("no timed PAR segments")
            if kind == "wav2vec2":
                v = wav2vec2_embedding(segs)
                rows[sid] = {f"w{i}": float(x) for i, x in enumerate(v)}
            elif kind == "egemaps":
                rows[sid] = egemaps_features(segs)
            else:
                rows[sid] = acoustic_features(segs)
        except Exception as e:
            print(f"  [warn] {sid}: {type(e).__name__}: {e!r}")
            continue
        new += 1
        if cache and new % 25 == 0:
            pd.DataFrame.from_dict(rows, orient="index").rename_axis("id").to_csv(cache)
            print(f"  ... {len(rows)} recordings processed")
    out = pd.DataFrame.from_dict(rows, orient="index")
    if cache and len(out):
        out.rename_axis("id").to_csv(cache)
    print(f"Audio ({kind}): found {n_found}/{len(df)} recordings, features for {len(out)}")
    return out.reindex(df["id"].values).reset_index(drop=True)
