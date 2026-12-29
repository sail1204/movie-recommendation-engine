"""Copy film descriptions from the older private database onto MovieLens 32M films.

A film is copied only when its MovieLens ID and its IMDb number both agree.
The result is a separate private database; the source files are not changed.
"""

from pathlib import Path
import sqlite3

OLD = Path("data/local/movie_recommendation_v3.sqlite")
NEW = Path("data/local/movielens_32m.sqlite")
TARGET = Path("data/local/descriptions.sqlite")


def main() -> None:
    db = sqlite3.connect(TARGET.resolve().as_uri(), uri=True)
    for name, path in (("old", OLD), ("new", NEW)):
        db.execute(f"ATTACH ? AS {name}", (path.resolve().as_uri() + "?mode=ro",))
    db.execute("DROP TABLE IF EXISTS descriptions")
    db.execute("""
        CREATE TABLE descriptions(movie_id INTEGER PRIMARY KEY, kind TEXT NOT NULL,
                                  text TEXT NOT NULL, source_page TEXT NOT NULL)""")
    db.execute("""
        INSERT INTO descriptions
        SELECT c.movie_id,
               CASE WHEN c.plot_text IS NOT NULL THEN 'plot' ELSE 'overview' END,
               trim(coalesce(c.plot_text, c.overview_text)),
               coalesce(c.plot_source, c.overview_source)
        FROM old.semantic_catalog c
        JOIN old.movie_links o USING(movie_id)
        JOIN new.links n USING(movie_id)
        WHERE coalesce(c.plot_text, c.overview_text) IS NOT NULL
          AND CAST(replace(o.imdb_id, 'tt', '') AS INTEGER) = CAST(n.imdb_id AS INTEGER)""")
    db.commit()
    had = db.execute("SELECT count(*) FROM old.semantic_catalog "
                     "WHERE coalesce(plot_text, overview_text) IS NOT NULL").fetchone()[0]
    copied = db.execute("SELECT count(*) FROM descriptions").fetchone()[0]
    print(f"copied {copied:,} of {had:,} described films")
    db.close()


if __name__ == "__main__":
    main()
