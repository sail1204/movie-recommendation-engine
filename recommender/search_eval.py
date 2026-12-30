"""Score keyword and semantic search on a fixed list of searches with known answers.

    .venv/bin/python -m recommender.search_eval

Each search has one right film. A hit means that film is in the top 5.
"""

from collections import Counter
from contextlib import closing
import csv
from pathlib import Path
import sqlite3
from statistics import median

from recommender import keywords
from recommender.popularity import LIKED

ROOT = Path(__file__).resolve().parents[1]
QUERIES = ROOT / "evals/search_queries.csv"


def read_queries(path: Path = QUERIES) -> list:
    with path.open(newline="") as handle:
        return [(row["query"], row["title"]) for row in csv.DictReader(handle)]


def rank_of(film: int, results: list) -> int | None:
    """1 for the first result, None if the film was not returned at all."""
    return next((place for place, (found, _) in enumerate(results, 1) if found == film), None)


def summary(ranks: list) -> tuple[int, int, float]:
    """(hits at 1, hits at 5, median rank). Missing films count as last."""
    placed = [rank or float("inf") for rank in ranks]
    return (sum(r <= 1 for r in placed), sum(r <= 5 for r in placed), median(placed))


def main() -> None:
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from recommender import search

    data = search.DATA
    sample = (data / "movielens_sample_10k.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(sample, uri=True)) as db:
        ids = {title: film for film, title in db.execute("SELECT movie_id, title FROM movies")}
        popularity = Counter(dict(db.execute(
            "SELECT movie_id, count(*) FROM ratings WHERE rating >= ? GROUP BY movie_id",
            (LIKED,))))
    texts = keywords.film_texts(data)
    cases = read_queries()
    for _, title in cases:
        if ids.get(title) not in texts:
            raise SystemExit(f"No described film called {title!r}")

    systems = {"keyword": lambda q: keywords.search(q, texts, popularity, len(texts))}
    for name, (model_name, prefix) in search.MODELS.items():
        stored = np.load(search.vectors_file(name))
        model = SentenceTransformer(model_name, local_files_only=True)
        systems[name] = lambda q, m=model, p=prefix, s=stored: search.nearest(
            m.encode(p + q, normalize_embeddings=True), s["vectors"], s["ids"], len(s["ids"]))

    ranks = {name: [] for name in systems}
    print("".join(f"{name:>9}" for name in systems) + "   rank of the right film")
    for query, title in cases:
        for name, find in systems.items():
            ranks[name].append(rank_of(ids[title], find(query)))
        print("".join(f"{ranks[name][-1] or '-':>9}" for name in systems) + f"   {title}")

    print(f"\n{len(cases)} searches, {len(texts):,} films")
    for name in systems:
        first, top5, middle = summary(ranks[name])
        print(f"{name:8} top 1: {first:2}   top 5: {top5:2}   median rank: {middle:g}")


if __name__ == "__main__":
    main()
