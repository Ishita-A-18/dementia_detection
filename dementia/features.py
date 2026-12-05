"""Linguistic feature extraction.

Feature groups (used by the ablation study):

    lexical     -- length, lexical diversity, word length
    pos         -- part-of-speech rates and ratios
    disfluency  -- fillers and immediate word repetitions (computable from
                   ASR output, as long as the ASR keeps fillers)
    semantic    -- Cookie Theft information units (picture content mentioned)
    annotation  -- codes only a human CHAT transcriber provides: retracing,
                   reformulation, fragments, pauses, error codes, incomplete
                   and off-task utterances. NOT available from ASR output.

POS tags come from the CHAT %mor tier when available (pos_source="mor"),
otherwise from NLTK (pos_source="nltk"). Use "nltk" whenever two conditions
must be comparable (e.g. manual vs. ASR-style text, or across corpora).
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd

from .data import FILLERS

FEATURE_GROUPS = {
    "lexical": ["n_words", "n_utterances", "mean_utt_len", "ttr", "mattr",
                "brunet_w", "honore_r", "avg_word_len"],
    "pos": ["noun_rate", "verb_rate", "pronoun_rate", "adj_rate", "adv_rate",
            "det_rate", "pronoun_noun_ratio", "verb_noun_ratio"],
    "disfluency": ["filler_rate", "repetition_rate"],
    "semantic": ["info_units", "info_unit_density"],
    "annotation": ["retrace_rate", "reformulation_rate", "fragment_rate",
                   "pause_rate", "unintelligible_rate", "word_error_rate",
                   "incomplete_utt_rate", "offtask_utt_rate", "gram_error_utt_rate"],
}

# Cookie Theft information units (after Croisile et al., 1996): a concept
# counts once if any of its surface forms is mentioned.
COOKIE_THEFT_UNITS = {
    "boy": {"boy", "son", "brother", "boys"},
    "girl": {"girl", "daughter", "sister", "girls"},
    "woman": {"mother", "mom", "mommy", "woman", "lady", "wife", "mama", "housewife"},
    "kitchen": {"kitchen"},
    "cookie": {"cookie", "cookies"},
    "jar": {"jar", "jars"},
    "stool": {"stool", "ladder"},
    "sink": {"sink"},
    "dishes": {"dish", "dishes", "plate", "plates", "cup", "cups", "saucer"},
    "water": {"water"},
    "window": {"window", "windows"},
    "curtains": {"curtain", "curtains", "drapes"},
    "cupboard": {"cupboard", "cupboards", "cabinet", "cabinets", "shelf"},
    "floor": {"floor"},
    "outside": {"outside", "garden", "yard", "lawn", "tree", "trees", "grass", "bushes"},
    "cloth": {"towel", "cloth", "dishcloth", "rag"},
    "faucet": {"faucet", "tap", "spigot"},
    "taking": {"steal", "stealing", "steals", "take", "taking", "takes", "grab", "grabbing",
               "reach", "reaching", "reaches", "get", "getting", "gets"},
    "falling": {"fall", "falling", "falls", "tip", "tipping", "tips", "topple", "toppling",
                "tilt", "tilting", "tumble", "tumbling"},
    "washing": {"wash", "washing", "washes", "dry", "drying", "dries", "wipe", "wiping", "wipes"},
    "overflowing": {"overflow", "overflowing", "overflows", "spill", "spilling", "spills",
                    "running", "flowing", "flooding", "dripping"},
}

_MOR_POS = {
    "noun": "noun", "propn": "noun", "n": "noun", "n:prop": "noun",
    "verb": "verb", "aux": "verb", "v": "verb", "cop": "verb", "mod": "verb",
    "pron": "pronoun", "pro": "pronoun",
    "adj": "adj", "adv": "adv", "det": "det",
}


def _penn_to_coarse(tag: str) -> str:
    if tag.startswith("NN"):
        return "noun"
    if tag.startswith("VB") or tag == "MD":
        return "verb"
    if tag in ("PRP", "PRP$", "WP", "WP$", "EX"):
        return "pronoun"
    if tag.startswith("JJ"):
        return "adj"
    if tag.startswith("RB"):
        return "adv"
    if tag in ("DT", "PDT", "WDT"):
        return "det"
    return "other"


# --------------------------------------------------------------------------
# Individual groups
# --------------------------------------------------------------------------

def _mattr(words, window=25):
    if not words:
        return 0.0
    if len(words) <= window:
        return len(set(words)) / len(words)
    counts = Counter(words[:window])
    total = len(counts)
    for i in range(window, len(words)):
        out, inc = words[i - window], words[i]
        counts[out] -= 1
        if counts[out] == 0:
            del counts[out]
        counts[inc] += 1
        total += len(counts)
    return total / (len(words) - window + 1) / window


def lexical_features(utterances: list) -> dict:
    words = [w for u in utterances for w in u.split() if w not in FILLERS]
    n, v = len(words), len(set(words))
    n_utt = sum(1 for u in utterances if any(w not in FILLERS for w in u.split()))
    if n == 0:
        return {k: 0.0 for k in FEATURE_GROUPS["lexical"]}
    v1 = sum(1 for c in Counter(words).values() if c == 1)
    return {
        "n_words": n,
        "n_utterances": n_utt,
        "mean_utt_len": n / max(n_utt, 1),
        "ttr": v / n,
        "mattr": _mattr(words),
        "brunet_w": n ** (v ** -0.165),
        "honore_r": 100 * math.log(n) / max(1 - v1 / v, 1 / v),
        "avg_word_len": float(np.mean([len(w) for w in words])),
    }


def disfluency_features(utterances: list) -> dict:
    tokens = [w for u in utterances for w in u.split()]
    content = [w for w in tokens if w not in FILLERS]
    n = max(len(content), 1)
    reps = sum(1 for a, b in zip(content, content[1:]) if a == b)
    return {
        "filler_rate": sum(w in FILLERS for w in tokens) / n,
        "repetition_rate": reps / n,
    }


def semantic_features(utterances: list) -> dict:
    words = {w for u in utterances for w in u.split()}
    n_words = max(sum(1 for u in utterances for w in u.split() if w not in FILLERS), 1)
    units = sum(1 for forms in COOKIE_THEFT_UNITS.values() if words & forms)
    return {"info_units": units, "info_unit_density": units / n_words}


def _pos_from_counts(counts: Counter, total: int) -> dict:
    total = max(total, 1)
    nouns = counts["noun"]
    return {
        "noun_rate": nouns / total,
        "verb_rate": counts["verb"] / total,
        "pronoun_rate": counts["pronoun"] / total,
        "adj_rate": counts["adj"] / total,
        "adv_rate": counts["adv"] / total,
        "det_rate": counts["det"] / total,
        "pronoun_noun_ratio": counts["pronoun"] / (nouns + 1),
        "verb_noun_ratio": counts["verb"] / (nouns + 1),
    }


def pos_features_mor(mor_tiers: list) -> dict:
    counts, total = Counter(), 0
    for tier in mor_tiers:
        for tok in tier.split():
            for part in tok.split("~"):           # clitics: pron|it~aux|be
                if "|" not in part:
                    continue                       # punctuation
                total += 1
                counts[_MOR_POS.get(part.split("|", 1)[0].lower(), "other")] += 1
    return _pos_from_counts(counts, total)


_TREEBANK = None


def pos_features_nltk(utterances: list) -> dict:
    global _TREEBANK
    import nltk
    from nltk.tokenize import TreebankWordTokenizer
    if _TREEBANK is None:
        _TREEBANK = TreebankWordTokenizer()
        try:
            nltk.pos_tag(["test"])
        except LookupError:
            nltk.download("averaged_perceptron_tagger_eng", quiet=True)
    counts, total = Counter(), 0
    for u in utterances:
        toks = [t for t in _TREEBANK.tokenize(" ".join(w for w in u.split() if w not in FILLERS))
                if re.search(r"[a-z]", t)]
        if not toks:
            continue
        for _, tag in nltk.pos_tag(toks):
            total += 1
            counts[_penn_to_coarse(tag)] += 1
    return _pos_from_counts(counts, total)


def annotation_features(raw_utterances: list, n_words: int) -> dict:
    joined = " ".join(raw_utterances)
    n = max(n_words, 1)
    n_utt = max(len(raw_utterances), 1)
    return {
        "retrace_rate": len(re.findall(r"\[/\]", joined)) / n,
        "reformulation_rate": len(re.findall(r"\[//+\]", joined)) / n,
        "fragment_rate": len(re.findall(r"&\+", joined)) / n,
        "pause_rate": len(re.findall(r"\(\.+\)", joined)) / n,
        "unintelligible_rate": len(re.findall(r"\b(?:xxx|yyy)\b", joined)) / n,
        "word_error_rate": len(re.findall(r"\[\*", joined)) / n,
        "incomplete_utt_rate": sum(bool(re.search(r"\+\.\.\.|\+/+\.|\+\.\.\?", u))
                                   for u in raw_utterances) / n_utt,
        "offtask_utt_rate": sum("[+ exc]" in u for u in raw_utterances) / n_utt,
        "gram_error_utt_rate": sum("[+ gram]" in u for u in raw_utterances) / n_utt,
    }


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def split_plain_text(text: str) -> list:
    """Split plain text (e.g. ASR output) into utterance-like chunks."""
    chunks = [c.strip() for c in re.split(r"[.!?]+", text.lower()) if c.strip()]
    return [" ".join(re.sub(r"[^a-z' ]", " ", c).split()) for c in chunks] or [""]


def features_from_utterances(utterances: list) -> dict:
    """Features available from plain text alone (no CHAT annotation, NLTK POS)."""
    feats = {}
    feats.update(lexical_features(utterances))
    feats.update(pos_features_nltk(utterances))
    feats.update(disfluency_features(utterances))
    feats.update(semantic_features(utterances))
    return feats


def features_from_transcript(t, pos_source: str = "mor", annotation: bool = True) -> dict:
    """All features for a parsed CHAT Transcript."""
    utts = t.spoken_utterances
    feats = {}
    feats.update(lexical_features(utts))
    has_mor = any(t.mor)
    if pos_source == "mor" and has_mor:
        feats.update(pos_features_mor(t.mor))
    else:
        feats.update(pos_features_nltk(utts))
    feats.update(disfluency_features(utts))
    feats.update(semantic_features(utts))
    if annotation:
        feats.update(annotation_features(t.raw_utterances, int(feats["n_words"])))
    return feats


def build_feature_matrix(transcripts: list, pos_source: str = "mor",
                         annotation: bool = True) -> pd.DataFrame:
    return pd.DataFrame([features_from_transcript(t, pos_source, annotation) for t in transcripts])


def build_text_feature_matrix(utterance_lists: list) -> pd.DataFrame:
    return pd.DataFrame([features_from_utterances(u) for u in utterance_lists])


def columns_for(groups) -> list:
    return [c for g in groups for c in FEATURE_GROUPS[g]]
