"""Find films whose description is closest in meaning to what you type.

    .venv/bin/python -m recommender.search "a space story about a father and daughter"
"""

import argparse
from pathlib import Path
import sqlite3

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data/local"
MODELS = {  # short name: (model, text the model expects before a search)
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
    "bge": ("BAAI/bge-small-en-v1.5",
            "Represent this sentence for searching relevant passages: "),
}


def vectors_file(name: str) -> Path:
    return DATA / f"embeddings_{name}.npz"


def nearest(query: np.ndarray, vectors: np.ndarray, ids: np.ndarray, top: int = 5) -> list:
    """(film ID, cosine similarity). All vectors must already have length 1."""
    scores = vectors @ query
    best = np.argsort(-scores, kind="stable")[:top]
    return [(int(ids[i]), float(scores[i])) for i in best]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    args = parser.parse_args()
    from sentence_transformers import SentenceTransformer

    db = sqlite3.connect((DATA / "movielens_32m.sqlite").as_uri() + "?mode=ro", uri=True)
    for name, (model_name, prefix) in MODELS.items():
        stored = np.load(vectors_file(name))
        model = SentenceTransformer(model_name, local_files_only=True)
        query = model.encode(prefix + args.query, normalize_embeddings=True)
        print(f"\n{name}")
        for film, score in nearest(query, stored["vectors"], stored["ids"]):
            title = db.execute("SELECT title FROM movies WHERE movie_id=?", (film,)).fetchone()[0]
            print(f"  {score:.2f}  {title}")
    db.close()


if __name__ == "__main__":
    main()
