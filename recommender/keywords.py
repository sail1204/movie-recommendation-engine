"""Basic word matching: the simple search that embeddings are compared against.

A film scores one point for each different search word found in its text. No
ranking by word rarity, no typo or plural handling.
"""

from array import array
from contextlib import closing
import re
import sqlite3

COMMON = frozenset(
    "a an and are as at be by for from has he her him his i in into is it its of "
    "on or she that the their them they this to was who with about film movie".split())


def words(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower())) - COMMON


def build_index(texts) -> dict:
    """Word to the films that contain it. texts: (film ID, set of words) pairs.

    Much smaller in memory than keeping a set of words for every film.
    """
    index = {}
    for film, have in texts:
        for word in have:
            index.setdefault(word, array("i")).append(film)
    return index


def search(query: str, index: dict, popularity: dict, top: int | None = 5) -> list:
    """(film ID, matched words), most matches first, then the more liked film."""
    matched = {}
    for word in words(query):
        for film in index.get(word, ()):
            matched.setdefault(film, set()).add(word)
    found = sorted(matched.items(),
                   key=lambda pair: (-len(pair[1]), -popularity.get(pair[0], 0), pair[0]))
    return found[:top]


def film_index(data) -> tuple[dict, set]:
    """(word index, IDs of the films in it) from each film's title, genres and description.

    The same text the embeddings are made from, so the two searches are compared fairly.
    """
    films = set()
    with closing(sqlite3.connect((data / "descriptions.sqlite").as_uri() + "?mode=ro",
                                 uri=True)) as db:
        db.execute("ATTACH ? AS sample",
                   ((data / "movielens_sample_10k.sqlite").as_uri() + "?mode=ro",))
        rows = db.execute("SELECT d.movie_id, m.title, m.genres, d.text "
                          "FROM descriptions d JOIN sample.movies m USING(movie_id)")

        def texts():
            for film, title, genres, text in rows:
                films.add(film)
                yield film, words(f"{title} {genres} {text}")

        return build_index(texts()), films
