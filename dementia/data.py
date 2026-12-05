"""Loading DementiaBank CHAT (.cha) transcripts.

This module deliberately does NOT depend on pylangacq: pylangacq's API has
changed across versions (``words(participants=...)`` silently stopped
working in 0.19+), and it strips the disfluency codes we need as features.
CHAT is a simple line format, so we parse it directly.

Relevant CHAT conventions (https://talkbank.org/manuals/CHAT.pdf):

    *PAR:   main tier of the participant (patient / control)
    *INV:   investigator -- always excluded
    %mor:   morphological tier (POS tags), aligned to the preceding main tier;
            already excludes fillers and retraced material
    &-uh    filler                  &+fr    word fragment
    &=laughs  non-verbal event      xxx     unintelligible
    [/]     repetition (retracing)  [//]    reformulation
    (.)     pause                   [* ...] word-level error
    [+ exc] utterance excluded from analysis (e.g. off-task remark)
    +...    trailing off / incomplete utterance
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

FILLERS = {"uh", "um", "er", "ah", "eh", "hm", "hmm", "mm", "uhm", "erm"}

# Diagnoses (from the @ID header) counted as "Alzheimer's disease" for the
# stricter --cohort ad setting.
AD_DIAGNOSES = {"probablead", "possiblead", "alzheimer's", "ad"}

_BULLET = re.compile(r"\x15[^\x15]*\x15")          # media time-stamps
_TIMESTAMP = re.compile(r"\b\d+_\d+\b")
_TIME = re.compile(r"(\d+)_(\d+)\x15?\s*$")                # last "start_end" on a main tier


@dataclass
class Transcript:
    path: Path
    diagnosis: str = ""
    age: str = ""
    sex: str = ""
    raw_utterances: list = field(default_factory=list)   # PAR main tier, CHAT codes intact
    mor: list = field(default_factory=list)              # aligned %mor tier ("" if absent)
    times: list = field(default_factory=list)            # aligned (start_ms, end_ms) or None
    turns: list = field(default_factory=list)            # every timed turn: (speaker, start_ms, end_ms)

    @property
    def spoken_utterances(self) -> list:
        """What was actually said, as plain lowercase text (fillers kept)."""
        return [" ".join(spoken_words(u)) for u in self.raw_utterances]


def _logical_lines(text: str) -> list:
    """CHAT continues long tiers on lines that start with a tab."""
    lines = []
    for line in text.splitlines():
        if line.startswith("\t") and lines:
            lines[-1] += " " + line.strip()
        else:
            lines.append(line.rstrip())
    return lines


def parse_chat(path, speaker: str = "PAR") -> Transcript:
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    t = Transcript(path=Path(path))
    in_target = False
    for line in _logical_lines(text):
        if line.startswith("@ID:"):
            fields = line.split("\t", 1)[-1].split("|")
            if len(fields) > 5 and fields[2] == speaker:
                t.age = fields[3].strip().rstrip(";.")
                t.sex = fields[4].strip()
                t.diagnosis = fields[5].strip()
        elif line.startswith("*"):
            who, _, body = line[1:].partition(":")
            who = who.strip()
            in_target = who == speaker
            m = _TIME.search(body)
            span = (int(m.group(1)), int(m.group(2))) if m else None
            if span:
                t.turns.append((who, *span))
            if in_target:
                body = _TIMESTAMP.sub(" ", _BULLET.sub(" ", body))
                t.raw_utterances.append(body.strip())
                t.mor.append("")
                t.times.append(span)
        elif line.startswith("%mor:") and in_target and t.mor:
            t.mor[-1] = line.split(":", 1)[1].strip()
    return t


def spoken_words(utterance: str, keep_fillers: bool = True) -> list:
    """Convert one CHAT main-tier utterance into the words that were spoken.

    Retraced material ("<the tree> [/] the tree") is kept, because it was
    actually said -- that is what an ASR system would hear. Fragments,
    non-verbal events, unintelligible markers and omitted words are dropped.
    """
    s = re.sub(r"\[[^\]]*\]", " ", utterance)        # [/] [//] [: x] [* e] [+ exc] ...
    s = re.sub(r"\(\.+\)", " ", s)                   # pauses
    s = s.replace("<", " ").replace(">", " ")
    s = s.replace("“", " ").replace("”", " ").replace("’", "'")
    words = []
    for tok in s.split():
        if tok.startswith("&-"):
            if keep_fillers:
                words.append(tok[2:].lower())
            continue
        if tok.startswith("&") or tok.startswith("0"):
            continue                                  # fragments, events, omitted words
        if tok.lower() in {"xxx", "yyy", "www"}:
            continue
        tok = re.sub(r"@[\w:]*", "", tok)             # word@o, word@l ...
        tok = re.sub(r"\$\w+", "", tok)               # Lu-style $co markers
        tok = re.sub(r"\([^)]*\)", "", tok)           # (be)cause -> cause
        tok = tok.replace("_", " ").replace("+", " ")
        for w in tok.lower().split():
            w = re.sub(r"[^a-z']", "", w).strip("'")
            if w:
                words.append(w)
    return words


# --------------------------------------------------------------------------
# Corpus loading
# --------------------------------------------------------------------------

# corpus name -> (label folder -> label, optional task sub-folder)
CORPUS_LAYOUTS = {
    "Pitt": ({"Dementia": 1, "Control": 0}, "cookie"),
    "Lu": ({"Dementia": 1, "Control": 0}, None),
}


def _speaker_id(corpus: str, stem: str) -> str:
    # Pitt files are <speaker>-<visit>.cha, e.g. 003-0 / 003-2.
    return f"{corpus}:{stem.split('-')[0]}"


def load_corpus(datasets_dir="datasets", corpus="Pitt", cohort="dementia",
                min_words: int = 1) -> pd.DataFrame:
    """Load one corpus as a DataFrame with one row per transcript.

    cohort:
        "dementia" -- everything in the Dementia folder vs Control (default;
                      Pitt's Dementia group includes probable/possible AD,
                      MCI, vascular dementia and a few others)
        "ad"       -- only probable/possible AD vs Control
    Label: 1 = dementia / AD (the positive class), 0 = control.
    """
    if corpus not in CORPUS_LAYOUTS:
        raise ValueError(f"Unknown corpus {corpus!r}; known: {list(CORPUS_LAYOUTS)}")
    if cohort not in ("dementia", "ad"):
        raise ValueError("cohort must be 'dementia' or 'ad'")

    label_dirs, task = CORPUS_LAYOUTS[corpus]
    root = Path(datasets_dir) / corpus
    rows, transcripts = [], {}
    for folder, label in label_dirs.items():
        d = root / folder / task if task else root / folder
        if not d.exists():
            raise FileNotFoundError(f"Expected transcripts under {d}")
        for f in sorted(d.glob("*.cha")):
            t = parse_chat(f)
            if label == 1 and cohort == "ad" and t.diagnosis.lower() not in AD_DIAGNOSES:
                continue
            text = " ".join(t.spoken_utterances)
            n_words = sum(w not in FILLERS for w in text.split())
            if n_words < min_words:
                continue
            sid = f"{corpus}:{f.stem}"
            transcripts[sid] = t
            rows.append({
                "id": sid,
                "speaker_id": _speaker_id(corpus, f.stem),
                "corpus": corpus,
                "label": label,
                "diagnosis": t.diagnosis or ("Control" if label == 0 else "unknown"),
                "age": pd.to_numeric(t.age, errors="coerce"),
                "sex": t.sex,
                "text": text,
                "path": str(f),
            })
    df = pd.DataFrame(rows)
    df.attrs["transcripts"] = transcripts
    return df


def transcripts_of(df: pd.DataFrame) -> list:
    """The parsed Transcript objects for each row of a loaded corpus."""
    return [df.attrs["transcripts"][i] for i in df["id"]]


def describe(df: pd.DataFrame) -> str:
    n_spk = df.groupby("label")["speaker_id"].nunique()
    lines = [
        f"{len(df)} transcripts from {df['speaker_id'].nunique()} speakers "
        f"({int((df.label == 1).sum())} dementia / {int((df.label == 0).sum())} control transcripts; "
        f"{n_spk.get(1, 0)} / {n_spk.get(0, 0)} speakers)",
        "Diagnoses: " + ", ".join(f"{k}={v}" for k, v in df["diagnosis"].value_counts().items()),
    ]
    return "\n".join(lines)
