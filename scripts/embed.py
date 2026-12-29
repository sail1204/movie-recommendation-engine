"""Turn every described film into numbers, once per model. Stored privately.

    .venv/bin/python -m scripts.embed
"""

import sqlite3

import numpy as np
from sentence_transformers import SentenceTransformer

from recommender.search import DATA, MODELS, vectors_file


def main() -> None:
    db = sqlite3.connect((DATA / "descriptions.sqlite").as_uri() + "?mode=ro", uri=True)
    db.execute("ATTACH ? AS full", ((DATA / "movielens_32m.sqlite").as_uri() + "?mode=ro",))
    rows = db.execute(
        "SELECT d.movie_id, m.title || '. ' || replace(m.genres, '|', ', ') || '. ' || d.text "
        "FROM descriptions d JOIN full.movies m USING(movie_id) ORDER BY d.movie_id").fetchall()
    db.close()
    ids = np.array([film for film, _ in rows])
    texts = [text for _, text in rows]
    for name, (model_name, _) in MODELS.items():
        model = SentenceTransformer(model_name, local_files_only=True)
        cut = sum(len(tokens) > model.max_seq_length
                  for tokens in model.tokenizer(texts)["input_ids"])
        vectors = model.encode(texts, batch_size=64, normalize_embeddings=True)
        np.savez(vectors_file(name), ids=ids, vectors=vectors)
        print(f"{name}: {len(ids):,} films, {cut / len(ids):.0%} too long and cut short")


if __name__ == "__main__":
    main()
