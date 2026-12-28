"""Score the popularity recommender on the validation window of the real ratings.

The last 10% of ratings (the test window) is set aside and never scored here.
Ratings are read one user at a time, so 32 million rows fit on a laptop.
"""

import argparse
from contextlib import closing
from datetime import datetime, timezone
from itertools import groupby, islice
from math import log2
from pathlib import Path
import sqlite3

from recommender.popularity import LIKED

K = 10


def cutoffs(db) -> tuple[int, int]:
    """Validation starts 80% of the way through time-ordered events, test at 90%."""
    total = db.execute("SELECT count(*) FROM ratings").fetchone()[0]
    at = "SELECT timestamp_utc FROM ratings ORDER BY timestamp_utc LIMIT 1 OFFSET ?"
    return tuple(db.execute(at, (total * tenths // 10,)).fetchone()[0]
                 for tenths in (8, 9))


def like_counts(db, before: int) -> dict[int, int]:
    return dict(db.execute(
        "SELECT movie_id, count(*) FROM ratings "
        "WHERE timestamp_utc < ? AND rating >= ? GROUP BY movie_id", (before, LIKED)))


def evaluate(db, start: int, end: int, leaky: bool = False) -> dict:
    """Same rules as popularity.rank_popular. Nothing from `end` onwards is read."""
    known = {row[0] for row in db.execute(
        "SELECT DISTINCT movie_id FROM ratings WHERE timestamp_utc < ?", (start,))}
    likes = like_counts(db, end if leaky else start)  # leaky peeks at the window
    ranked = sorted(known, key=lambda film: (-likes.get(film, 0), film))

    users = new_users = liked_films = cold = hits = 0
    recall = ndcg = 0.0
    shown = set()
    rows = db.execute(
        "SELECT user_id, movie_id, rating, timestamp_utc FROM ratings "
        "WHERE timestamp_utc < ? ORDER BY user_id", (end,))
    for _, group in groupby(rows, key=lambda row: row[0]):
        seen, targets, own = set(), set(), set()
        for _, film, rating, time in group:
            if time < start:
                seen.add(film)
            elif rating >= LIKED:
                own.add(film)
                if film in known:
                    targets.add(film)
                else:
                    cold += 1
        if not targets:
            continue
        unseen = (film for film in ranked if film not in seen)
        if leaky:
            # A user's own later likes are the answer, so take them out of the counts.
            pool = list(islice(unseen, K + len(own)))
            pool.sort(key=lambda f: (-(likes.get(f, 0) - (f in own)), f))
            top = pool[:K]
        else:
            top = list(islice(unseen, K))

        users += 1
        new_users += not seen
        liked_films += len(targets)
        shown.update(top)
        found = [i for i, film in enumerate(top) if film in targets]
        hits += bool(found)
        recall += len(found) / len(targets)
        best = sum(1 / log2(i + 2) for i in range(min(K, len(targets))))
        ndcg += sum(1 / log2(i + 2) for i in found) / best

    return {
        "users": users,
        "new_users": new_users,
        "liked_films": liked_films,
        "cold_likes_excluded": cold,
        "users_with_a_hit": hits,
        "recall": recall / users if users else 0.0,
        "ndcg": ndcg / users if users else 0.0,
        "films_shown": len(shown),
        "catalogue": len(known),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/local/movielens_32m.sqlite"))
    uri = parser.parse_args().db.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        start, end = cutoffs(db)
        day = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat()
        print(f"validation window: {day(start)} to {day(end)} (end excluded)")
        for label, leaky in (("honest", False), ("leaky", True)):
            print(label, evaluate(db, start, end, leaky), flush=True)


if __name__ == "__main__":
    main()
