"""Matrix factorisation: learn a short list of numbers for every user and film.

Implicit alternating least squares (Hu, Koren and Volinsky, 2008) on likes only.
A user's score for a film is the dot product of their two lists. Likes count for
more than blanks, and a blank is weak evidence, not a dislike.
"""

import numpy as np

FACTORS = 32     # numbers per user and film
PENALTY = 10.0   # keeps the numbers small, so it does not memorise
LIKE_WEIGHT = 10.0  # how much more a like counts than a blank
ROUNDS = 10
SEED = 42


def solve(others: np.ndarray, base: np.ndarray, rows: np.ndarray, weight: float) -> np.ndarray:
    """One user's (or film's) numbers, holding the other side fixed.

    base is others.T @ others plus the penalty; rows are the ones they are linked to.
    """
    liked = others[rows]
    return np.linalg.solve(base + weight * liked.T @ liked,
                           (1 + weight) * liked.sum(axis=0))


def side(links: list, others: np.ndarray, penalty: float, weight: float) -> np.ndarray:
    base = others.T @ others + penalty * np.eye(others.shape[1])
    return np.stack([solve(others, base, rows, weight) for rows in links])


class Model:
    """Trained film numbers. Any set of liked films can be turned into user numbers."""

    def __init__(self, liked: dict, factors: int = FACTORS, penalty: float = PENALTY,
                 weight: float = LIKE_WEIGHT, rounds: int = ROUNDS) -> None:
        self.films = sorted({film for films in liked.values() for film in films})
        self.column = {film: i for i, film in enumerate(self.films)}
        by_user = [np.array([self.column[f] for f in sorted(liked[u])], dtype=int)
                   for u in sorted(liked)]
        by_film = [[] for _ in self.films]
        for row, columns in enumerate(by_user):
            for column in columns:
                by_film[column].append(row)
        by_film = [np.array(rows, dtype=int) for rows in by_film]

        numbers = np.random.default_rng(SEED).normal(0, 0.01, (len(self.films), factors))
        for _ in range(rounds):
            users = side(by_user, numbers, penalty, weight)
            numbers = side(by_film, users, penalty, weight)
        self.numbers, self.penalty, self.weight = numbers, penalty, weight
        self.base = numbers.T @ numbers + penalty * np.eye(factors)

    def recommend(self, mine: set, seen: set, top: int = 10) -> list:
        """(film ID, score), best first, never one already seen."""
        rows = np.array([self.column[f] for f in mine if f in self.column], dtype=int)
        if not len(rows):
            return []
        scores = self.numbers @ solve(self.numbers, self.base, rows, self.weight)
        found = []
        for i in np.argsort(-scores, kind="stable"):
            if self.films[i] not in seen:
                found.append((self.films[i], float(scores[i])))
                if len(found) == top:
                    break
        return found
