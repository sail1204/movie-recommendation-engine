"""Recommend films liked by the k people whose taste is closest to yours.

Compares with popularity on returning users only (people with earlier likes),
because someone with no history has no neighbours.

    python3 -m recommender.neighbours --k 50
    python3 -m recommender.neighbours --picks 5

--picks N pretends we know only N of each user's likes, as after onboarding.
It scores the same users (20 or more earlier likes) whatever N is.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from heapq import nlargest
from itertools import islice
from pathlib import Path
import random
import sqlite3

from recommender.evaluate import K as TOP, cutoffs
from recommender.popularity import LIKED


def similarity(mine: set, theirs: set) -> float:
    """Films both like divided by films either likes (Jaccard)."""
    either = len(mine | theirs)
    return len(mine & theirs) / either if either else 0.0


def closest(user, liked: dict, k: int) -> list:
    """The k most similar people as (similarity, user), ignoring those with none."""
    mine = liked[user]
    others = ((similarity(mine, theirs), other)
              for other, theirs in liked.items() if other != user)
    return nlargest(k, (pair for pair in others if pair[0] > 0))


def recommend(user, liked: dict, seen: set, popular: list, k: int) -> list:
    """Top films for one user. Gaps are filled from the popular list."""
    scores = Counter()
    for weight, other in closest(user, liked, k):
        for film in liked[other] - seen:
            scores[film] += weight
    best = sorted(scores, key=lambda film: (-scores[film], film))[:TOP]
    filler = (f for f in popular if f not in seen and f not in best)
    return best + list(islice(filler, TOP - len(best)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=50, help="how many neighbours vote")
    parser.add_argument("--picks", type=int, choices=range(1, 21), metavar="1-20",
                        help="use only this many of each user's likes")
    parser.add_argument("--db", type=Path,
                        default=Path("data/local/movielens_sample_10k.sqlite"))
    args = parser.parse_args()
    if args.k < 1:
        parser.error("k must be at least 1")

    uri = args.db.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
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

    counts = Counter(film for films in liked.values() for film in films)
    popular = sorted(known, key=lambda film: (-counts[film], film))
    people = [u for u in later if u in liked and later[u] & known]

    if args.picks:
        people = sorted(u for u in people if len(liked[u]) >= 20)

    hits = Counter()
    for user in people:
        known_likes = liked
        if args.picks:
            chosen = random.Random(user).sample(sorted(liked[user]), args.picks)
            known_likes = {**liked, user: set(chosen)}
        hits["popular"] += bool(
            later[user] & set(islice((f for f in popular if f not in seen[user]), TOP)))
        hits["neighbours"] += bool(
            later[user] & set(recommend(user, known_likes, seen[user], popular, args.k)))

    print(f"returning users scored: {len(people)}")
    for name in ("popular", "neighbours"):
        label = name if name == "popular" else f"neighbours (k={args.k})"
        print(f"{label:22} {hits[name]} got a hit ({hits[name] / len(people):.1%})")


if __name__ == "__main__":
    main()
