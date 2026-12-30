"""Basic word matching: the simple search that embeddings are compared against.

A film scores one point for each different search word found in its text. No
ranking by word rarity, no typo or plural handling.
"""

import re

COMMON = frozenset(
    "a an and are as at be by for from has he her him his i in into is it its of "
    "on or she that the their them they this to was who with about film movie".split())


def words(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower())) - COMMON


def search(query: str, texts: dict, popularity: dict, top: int = 5) -> list:
    """(film ID, matched words), most matches first, then the more liked film."""
    wanted = words(query)
    found = [(film, wanted & have) for film, have in texts.items()]
    found = [pair for pair in found if pair[1]]
    found.sort(key=lambda pair: (-len(pair[1]), -popularity.get(pair[0], 0), pair[0]))
    return found[:top]
