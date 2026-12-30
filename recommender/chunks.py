"""Cut long descriptions into overlapping pieces, and search by the best piece."""

from contextlib import closing
import sqlite3

import numpy as np

MODEL = "bge"
SIZES = {100: 20, 200: 40, 300: 50}  # words in a chunk: words shared with the next one


def split(text: str, size: int, overlap: int) -> list:
    """Pieces of up to `size` words; each repeats the last `overlap` words of the one before."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    step = size - overlap
    return [" ".join(words[start:start + size])
            for start in range(0, max(len(words) - overlap, 1), step)]


def film_descriptions(data) -> list:
    """(film ID, title, genres, description), in film ID order."""
    with closing(sqlite3.connect((data / "descriptions.sqlite").as_uri() + "?mode=ro",
                                 uri=True)) as db:
        db.execute("ATTACH ? AS sample",
                   ((data / "movielens_sample_10k.sqlite").as_uri() + "?mode=ro",))
        return db.execute(
            "SELECT d.movie_id, m.title, replace(m.genres, '|', ', '), d.text "
            "FROM descriptions d JOIN sample.movies m USING(movie_id) "
            "ORDER BY d.movie_id").fetchall()


def chunks_file(data, size: int):
    return data / f"chunks_{size}.npz"


def best_per_film(query, vectors, ids, top: int | None = None) -> list:
    """(film ID, chunk row) for each film's closest chunk, closest film first."""
    order = np.argsort(-(vectors @ query), kind="stable")
    _, first = np.unique(ids[order], return_index=True)
    rows = order[np.sort(first)][:top]
    return [(int(ids[row]), int(row)) for row in rows]
