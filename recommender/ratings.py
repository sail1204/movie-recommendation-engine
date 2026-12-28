"""Load explicit rating events from the synthetic fixture or local SQLite."""

import argparse
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3


@dataclass(frozen=True)
class Rating:
    user_id: int
    movie_id: int
    rating: float
    timestamp_utc: int

    def __post_init__(self) -> None:
        if any(type(value) is not int for value in
               (self.user_id, self.movie_id, self.timestamp_utc)):
            raise ValueError("IDs and timestamp must be integers")
        if type(self.rating) not in (int, float) or self.rating not in (
            0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5
        ):
            raise ValueError("Rating must be a half-star increment from 0.5 to 5")


# Temporal fixture v1: seed=1, A=2, B=3, C=4, D=5, reader=1.
SYNTHETIC_RATINGS = (
    Rating(1, 1, 5, 1),
    Rating(2, 2, 5, 2),
    Rating(3, 2, 4, 3),
    Rating(4, 3, 4, 4),
    Rating(5, 4, 2, 8),
    Rating(1, 3, 5, 12),
    Rating(6, 3, 5, 13),
    Rating(7, 3, 5, 14),
    Rating(8, 5, 5, 15),
)


def read_ratings(path: Path) -> tuple[Rating, ...]:
    """Read only the explicit event columns in deterministic temporal order."""
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(ratings)")}
        required = {"user_id", "movie_id", "rating", "timestamp_utc"}
        if missing := required - columns:
            raise ValueError(f"Missing ratings columns: {', '.join(sorted(missing))}")
        rows = db.execute("""
            SELECT user_id, movie_id, rating, timestamp_utc
            FROM ratings
            ORDER BY timestamp_utc, user_id, movie_id
        """)
        events = tuple(Rating(*row) for row in rows)
    if len({(event.user_id, event.movie_id) for event in events}) != len(events):
        raise ValueError("Ratings must be unique per user and movie")
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="Optional local SQLite database")
    args = parser.parse_args()
    try:
        events = SYNTHETIC_RATINGS if args.db is None else read_ratings(args.db)
    except (ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Could not load ratings: {error}\n")
    source = "synthetic fixture v1" if args.db is None else "local SQLite"
    print(f"{source}: {len(events):,} ratings")


if __name__ == "__main__":
    main()
