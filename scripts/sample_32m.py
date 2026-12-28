"""Make a private development sample: 10,000 random users with all their ratings."""

from pathlib import Path
import random
import sqlite3

SOURCE = Path("data/local/movielens_32m.sqlite")
TARGET = Path("data/local/movielens_sample_10k.sqlite")
USERS = 10_000
SEED = 42


def main() -> None:
    if TARGET.exists():
        raise SystemExit(f"{TARGET} already exists; delete it to rebuild.")
    partial = TARGET.with_suffix(".partial.sqlite")
    partial.unlink(missing_ok=True)
    db = sqlite3.connect(partial.resolve().as_uri(), uri=True)
    db.execute("ATTACH ? AS full", (SOURCE.resolve().as_uri() + "?mode=ro",))

    everyone = [r[0] for r in db.execute(
        "SELECT DISTINCT user_id FROM full.ratings ORDER BY user_id")]
    db.execute("CREATE TEMP TABLE chosen(user_id INTEGER PRIMARY KEY)")
    db.executemany("INSERT INTO chosen VALUES (?)",
                   [(u,) for u in random.Random(SEED).sample(everyone, USERS)])

    pick = "WHERE user_id IN (SELECT user_id FROM chosen)"
    db.execute(f"CREATE TABLE ratings AS SELECT * FROM full.ratings {pick}")
    db.execute(f"CREATE TABLE tags AS SELECT * FROM full.tags {pick}")
    for table in ("movies", "links"):
        db.execute(f"CREATE TABLE {table} AS SELECT * FROM full.{table}")
    for column in ("movie_id", "user_id", "timestamp_utc"):
        db.execute(f"CREATE INDEX ratings_{column} ON ratings({column})")
    db.commit()
    print("users, films, ratings:", db.execute(
        "SELECT count(DISTINCT user_id), count(DISTINCT movie_id), count(*) "
        "FROM ratings").fetchone())
    db.close()
    partial.rename(TARGET)


if __name__ == "__main__":
    main()
