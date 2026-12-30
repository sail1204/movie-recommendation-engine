"""Combine ranked lists by reciprocal rank fusion."""

K = 60  # The usual default. Larger values flatten the gap between 1st and 10th.


def fuse(*rankings: list, k: int = K) -> list:
    """Each ranking is (film ID, anything), best first. A film scores 1 / (k + position)
    in every list it appears in. Returns (film ID, score), highest first."""
    scores = {}
    for ranking in rankings:
        for place, (film, _) in enumerate(ranking, 1):
            scores[film] = scores.get(film, 0.0) + 1 / (k + place)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
