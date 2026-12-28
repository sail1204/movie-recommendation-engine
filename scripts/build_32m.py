"""Load the MovieLens 32M CSV files into a private SQLite database.

Column names match the ratings loader. Nothing is filtered or changed.
"""

import csv
from pathlib import Path
import sqlite3

SOURCE = Path("data/local/ml-32m/ml-32m")
TARGET = Path("data/local/movielens_32m.sqlite")

TABLES = {
    "ratings": "user_id INTEGER, movie_id INTEGER, rating REAL, timestamp_utc INTEGER",
    "movies": "movie_id INTEGER PRIMARY KEY, title TEXT, genres TEXT",
    "links": "movie_id INTEGER PRIMARY KEY, imdb_id TEXT, tmdb_id INTEGER",
    "tags": "user_id INTEGER, movie_id INTEGER, tag TEXT, timestamp_utc INTEGER",
}


def main() -> None:
    if TARGET.exists():
        raise SystemExit(f"{TARGET} already exists; delete it to rebuild.")
    partial = TARGET.with_suffix(".partial.sqlite")
    partial.unlink(missing_ok=True)
    db = sqlite3.connect(partial)
    for table, columns in TABLES.items():
        db.execute(f"CREATE TABLE {table}({columns})")
        with open(SOURCE / f"{table}.csv", newline="", encoding="utf-8") as file:
            rows = csv.reader(file)
            next(rows)  # header
            marks = ",".join("?" * len(columns.split(",")))
            db.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)
        db.commit()
        print(table, f"{db.execute(f'SELECT count(*) FROM {table}').fetchone()[0]:,}")
    db.execute("CREATE INDEX ratings_movie ON ratings(movie_id)")
    db.execute("CREATE INDEX ratings_user ON ratings(user_id)")
    db.execute("CREATE INDEX ratings_time ON ratings(timestamp_utc)")
    db.commit()
    db.close()
    partial.rename(TARGET)


if __name__ == "__main__":
    main()
