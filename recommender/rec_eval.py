"""Compare recommenders on returning users in the validation window.

    .venv/bin/python -m recommender.rec_eval

Each method gives every user 10 films, using only ratings from before the
window. The films that user went on to like in the window are the answers.
"""

from collections import Counter, defaultdict
from contextlib import closing
from itertools import islice
from math import log2
from pathlib import Path
import sqlite3

from recommender.evaluate import K as TOP, cutoffs
from recommender.neighbours import closest
from recommender.popularity import LIKED

NEIGHBOUR_COUNTS = (5, 50, 500)


def split(db) -> tuple:
    """(liked before, seen before, liked in the window, films known before)."""
    start, end = cutoffs(db)
    liked, seen, later, known = defaultdict(set), defaultdict(set), defaultdict(set), set()
    for user, film, rating, time in db.execute(
            "SELECT user_id, movie_id, rating, timestamp_utc FROM ratings "
            "WHERE timestamp_utc < ?", (end,)):
        if time < start:
            known.add(film)
            seen[user].add(film)
            if rating >= LIKED:
                liked[user].add(film)
        elif rating >= LIKED:
            later[user].add(film)
    return dict(liked), dict(seen), dict(later), known


def ndcg(shown: list, wanted: set) -> float:
    """1 when every film the user went on to like is at the top of the list."""
    got = sum(1 / log2(place + 2) for place, film in enumerate(shown) if film in wanted)
    best = sum(1 / log2(place + 2) for place in range(min(TOP, len(wanted))))
    return got / best if best else 0.0


def vote(neighbours: list, liked: dict, seen: set, popular: list) -> list:
    """neighbours.recommend, for a list of neighbours already found."""
    scores = Counter()
    for weight, other in neighbours:
        for film in liked[other] - seen:
            scores[film] += weight
    best = sorted(scores, key=lambda film: (-scores[film], film))[:TOP]
    filler = (f for f in popular if f not in seen and f not in best)
    return best + list(islice(filler, TOP - len(best)))


def evaluate(liked: dict, seen: dict, later: dict, known: set,
             counts: tuple = NEIGHBOUR_COUNTS) -> tuple[int, dict]:
    """(users scored, {method: scores}). Method 0 is popularity, "mf" is matrix
    factorisation and other numbers are k similar people."""
    from recommender.factorise import Model

    likes = Counter(film for films in liked.values() for film in films)
    popular = sorted(known, key=lambda film: (-likes[film], film))
    people = [u for u in later if u in liked and later[u] & known]
    lists = {k: [] for k in (0, *counts)}
    for user in people:
        lists[0].append(list(islice((f for f in popular if f not in seen[user]), TOP)))
        nearest = closest(user, liked, max(counts))  # closest first, so slicing is safe
        for k in counts:
            lists[k].append(vote(nearest[:k], liked, seen[user], popular))

    model = Model(liked)
    lists["mf"] = [[film for film, _ in model.recommend(liked[u], seen[u], TOP)]
                   for u in people]

    results = {}
    for method, shown in lists.items():
        pairs = [(films, later[user] & known) for films, user in zip(shown, people)]
        results[method] = {
            "hit_rate": sum(bool(wanted & set(films)) for films, wanted in pairs) / len(people),
            "recall": sum(len(wanted & set(films)) / len(wanted)
                          for films, wanted in pairs) / len(people),
            "ndcg": sum(ndcg(films, wanted) for films, wanted in pairs) / len(people),
            "films_shown": len({film for films in shown for film in films}),
        }
    return len(people), results


def main() -> None:
    path = Path("data/local/movielens_sample_10k.sqlite").resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        users, results = evaluate(*split(db))
    print(f"returning users scored: {users}")
    for method, scores in results.items():
        name = {0: "popular", "mf": "factorisation"}.get(method, f"neighbours k={method}")
        print(f"{name:18} hit rate {scores['hit_rate']:.1%}  recall {scores['recall']:.3f}  "
              f"NDCG {scores['ndcg']:.3f}  films shown {scores['films_shown']:,}")


if __name__ == "__main__":
    main()
