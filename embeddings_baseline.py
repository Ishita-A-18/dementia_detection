"""
Pretrained sentence-embedding baseline (sentence-transformers).

Each participant utterance is embedded separately and the utterance vectors
are mean-pooled into one transcript vector. (Embedding the whole transcript
at once would silently truncate long descriptions at the model's 256-token
limit.) Evaluated with the same repeated speaker-grouped CV as the main
pipeline, so the numbers are directly comparable.

Requires: pip install sentence-transformers
The model is downloaded from the Hugging Face Hub on first use; embeddings
are cached in results/ so re-runs are fast.

Usage:
    python embeddings_baseline.py [--model all-MiniLM-L6-v2] [--cohort dementia]
    python embeddings_baseline.py --model all-mpnet-base-v2
Output: results/embeddings_<model>_<cohort>.csv
"""

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dementia.data import describe, load_corpus, transcripts_of
from dementia.evaluation import results_table, run_cv


def embed_transcripts(utterance_lists, model_name, cache: Path):
    if cache.exists():
        print(f"Using cached embeddings {cache}")
        return np.load(cache)
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise SystemExit("sentence-transformers is not installed: pip install sentence-transformers")
    model = SentenceTransformer(model_name)
    flat = [u if u.strip() else "." for us in utterance_lists for u in us]
    owner = np.repeat(np.arange(len(utterance_lists)), [len(us) for us in utterance_lists])
    vecs = model.encode(flat, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    E = np.vstack([vecs[owner == i].mean(0) for i in range(len(utterance_lists))])
    np.save(cache, E)
    return E


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets_dir", default="datasets")
    ap.add_argument("--cohort", default="dementia", choices=["dementia", "ad"])
    ap.add_argument("--model", default="all-MiniLM-L6-v2")
    ap.add_argument("--n_repeats", type=int, default=10)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)

    df = load_corpus(args.datasets_dir, "Pitt", args.cohort)
    print(describe(df))
    utts = [[u for u in t.spoken_utterances if u] for t in transcripts_of(df)]
    tag = args.model.replace("/", "_")
    E = embed_transcripts(utts, args.model, out / f"embeddings_{tag}_{args.cohort}.npy")
    print(f"Embedding matrix: {E.shape}")

    y, groups = df["label"].values, df["speaker_id"].values
    models = {
        f"{args.model} + LogReg": Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(
            max_iter=5000, class_weight="balanced", C=0.1))]),
        f"{args.model} + SVM-RBF": Pipeline([("scale", StandardScaler()), ("clf", SVC(class_weight="balanced"))]),
    }
    results = []
    for name, m in models.items():
        res = run_cv(name, m, E, y, groups, n_repeats=args.n_repeats, seed=0)
        results.append(res)
        print(res.short())
    results_table(results).to_csv(out / f"embeddings_{tag}_{args.cohort}.csv", index=False)
    print(f"Saved -> {out / f'embeddings_{tag}_{args.cohort}.csv'}")


if __name__ == "__main__":
    main()
