"""Loader for the ADReSS 2020 challenge data (Luz et al., Interspeech 2020).

Expected layout (DementiaBank media server, 0extra/ADReSS-2020, plus the
labels file from https://talkbank.org/dementia/ADReSS-2020/):

    datasets/ADReSS-IS2020/
        ADReSS-IS2020-data/train/transcription/{cc,cd}/S*.cha
        ADReSS-IS2020-data/train/{cc,cd}_meta_data.txt
        ADReSS-IS2020-data/test/transcription/S*.cha
        2020Labels.txt                     (test labels: ID; age; gender; Label; mmse)

ADReSS transcripts use an older CHAT convention for two codes, which are
rewritten to the convention of the Pitt files so that every feature means
the same thing in both corpora:
    &uh, &um ...  (filler)         -> &-uh, &-um
    &lit          (word fragment)  -> &+lit
Every other annotation code ([/], [//], [*], (.), +..., [+ exc], ...) is
already identical.

ADReSS is derived from the Pitt Cookie Theft recordings with anonymised IDs,
so its test speakers are also in Pitt: never evaluate a Pitt-trained model
on the ADReSS test set.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .data import FILLERS, parse_chat

_FILLER_OLD = re.compile(r"&(" + "|".join(sorted(FILLERS, key=len, reverse=True)) + r")\b")
_FRAGMENT_OLD = re.compile(r"&(?![-+=])(?=\w)")


def _modernise(utterance: str) -> str:
    u = _FILLER_OLD.sub(r"&-\1", utterance)
    return _FRAGMENT_OLD.sub("&+", u)


def _read_meta(path) -> pd.DataFrame:
    d = pd.read_csv(path, sep=";", skipinitialspace=True, dtype=str)
    d.columns = [c.strip().lower() for c in d.columns]
    return d.apply(lambda c: c.str.strip())


def load_adress(datasets_dir="datasets", folder="ADReSS-IS2020") -> pd.DataFrame:
    """One row per speaker, columns as in data.load_corpus plus split and mmse."""
    root = Path(datasets_dir) / folder
    data = root / "ADReSS-IS2020-data"
    labels_file = root / "2020Labels.txt"
    if not labels_file.exists():
        raise FileNotFoundError(f"{labels_file} missing: download 2020Labels.txt from "
                                "https://talkbank.org/dementia/ADReSS-2020/")

    meta = {}
    for group, label in [("cc", 0), ("cd", 1)]:
        for _, r in _read_meta(data / "train" / f"{group}_meta_data.txt").iterrows():
            meta[r["id"]] = ("train", label, r["age"], r["gender"], r["mmse"],
                             data / "train" / "transcription" / group / f"{r['id']}.cha")
    test = _read_meta(labels_file)
    for _, r in test.iterrows():
        sex = {"0": "male", "1": "female"}.get(r["gender"], r["gender"])
        meta[r["id"]] = ("test", int(r["label"]), r["age"], sex, r["mmse"],
                         data / "test" / "transcription" / f"{r['id']}.cha")

    rows, transcripts = [], {}
    for sid, (split, label, age, sex, mmse, path) in sorted(meta.items()):
        if not path.exists():
            raise FileNotFoundError(path)
        t = parse_chat(path)
        t.raw_utterances = [_modernise(u) for u in t.raw_utterances]
        key = f"ADReSS:{sid}"
        transcripts[key] = t
        rows.append({
            "id": key, "speaker_id": key, "corpus": "ADReSS", "split": split, "label": label,
            "diagnosis": "AD" if label else "Control",
            "age": pd.to_numeric(age, errors="coerce"), "sex": sex,
            "mmse": pd.to_numeric(mmse, errors="coerce"),
            "text": " ".join(t.spoken_utterances), "path": str(path),
        })
    df = pd.DataFrame(rows)
    df.attrs["transcripts"] = transcripts
    return df
