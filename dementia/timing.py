"""Temporal (speech-timing) features from CHAT utterance time-stamps.

Every Pitt Cookie Theft transcript is time-aligned to its recording: each
main-tier line ends with "start_end" in milliseconds. That alignment gives
a speech modality without needing the audio itself: how fast the person
speaks, how long they pause, how quickly they respond to the investigator,
and how much of the task time they spend talking. The same quantities can
be measured from raw audio with voice-activity detection or ASR word
time-stamps, so they are not tied to manual transcription.

Only participant (PAR) utterances that carry a time-stamp are used (~93%
of utterances in Pitt Cookie Theft). Pauses *inside* an utterance are not
visible at this granularity; they need word-level alignment or audio.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import FILLERS

TIMING_FEATURES = [
    "task_duration_s",        # first PAR onset -> last PAR offset
    "speaking_time_s",        # summed PAR utterance durations
    "speaking_ratio",         # speaking time / task duration
    "speech_rate_wps",        # words per second of speaking time
    "mean_utt_dur_s",
    "max_utt_dur_s",
    "mean_pause_s",           # between consecutive PAR utterances (no INV turn between)
    "max_pause_s",
    "long_pauses_per_min",    # pauses > 2 s
    "mean_response_latency_s",  # INV turn end -> next PAR onset (NaN if never preceded by INV)
]
# Data-quality column, saved alongside but NOT used as a model feature.
QC_FEATURES = ["timed_fraction"]        # share of PAR utterances that carry a time-stamp


def timing_features(t) -> dict:
    timed = [(span, len([w for w in u.split() if w not in FILLERS]))
             for span, u in zip(t.times, t.spoken_utterances) if span]
    out = {k: np.nan for k in TIMING_FEATURES + QC_FEATURES}
    out["timed_fraction"] = len(timed) / max(len(t.times), 1)
    if len(timed) < 2:
        return out

    spans = np.array([s for s, _ in timed], dtype=float) / 1000.0
    words = np.array([n for _, n in timed], dtype=float)
    dur = np.clip(spans[:, 1] - spans[:, 0], 1e-3, None)
    task = spans[-1, 1] - spans[0, 0]
    speaking = dur.sum()

    # Pauses: gaps between consecutive PAR utterances with no INV turn between.
    pauses, latencies = [], []
    turns = sorted(t.turns, key=lambda x: x[1])
    prev = None
    for who, s, e in turns:
        if prev is not None:
            gap = (s - prev[2]) / 1000.0
            if who == "PAR" and prev[0] == "PAR":
                pauses.append(max(gap, 0.0))
            elif who == "PAR" and prev[0] != "PAR":
                latencies.append(max(gap, 0.0))
        prev = (who, s, e)
    pauses = np.array(pauses) if pauses else np.array([0.0])

    out.update({
        "task_duration_s": task,
        "speaking_time_s": speaking,
        "speaking_ratio": min(speaking / task, 1.0) if task > 0 else np.nan,
        "speech_rate_wps": words.sum() / speaking,
        "mean_utt_dur_s": dur.mean(),
        "max_utt_dur_s": dur.max(),
        "mean_pause_s": pauses.mean(),
        "max_pause_s": pauses.max(),
        "long_pauses_per_min": (pauses > 2.0).sum() / (task / 60.0) if task > 0 else np.nan,
        "mean_response_latency_s": float(np.mean(latencies)) if latencies else np.nan,
    })
    return out


def build_timing_matrix(transcripts: list) -> pd.DataFrame:
    return pd.DataFrame([timing_features(t) for t in transcripts])[TIMING_FEATURES + QC_FEATURES]
