"""
Convert CHAT (.cha) transcripts to plain .txt containing only what the
participant (PAR) said -- one utterance per line, CHAT codes removed,
fillers kept. Useful for inspecting transcripts or feeding other tools.

Usage:
    python cha_to_txt.py --input_dir datasets/Pitt/Dementia/cookie --output_dir txt/Dementia
    python cha_to_txt.py --input_dir ... --output_dir ... --no_fillers
"""
import argparse
from pathlib import Path

from dementia.data import parse_chat, spoken_words


def convert_folder(input_dir: str, output_dir: str, keep_fillers: bool = True):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(input_dir).glob("*.cha"))
    if not files:
        print(f"No .cha files found in {input_dir}")
        return
    for f in files:
        t = parse_chat(f)
        lines = [" ".join(spoken_words(u, keep_fillers)) for u in t.raw_utterances]
        lines = [l for l in lines if l]
        (out / f"{f.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"  {f.name} -> {f.stem}.txt ({sum(len(l.split()) for l in lines)} words, dx={t.diagnosis})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--no_fillers", action="store_true")
    a = ap.parse_args()
    convert_folder(a.input_dir, a.output_dir, keep_fillers=not a.no_fillers)
