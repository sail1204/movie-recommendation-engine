"""Recommend the films most people liked before a cutoff date."""

from collections import Counter

from recommender.ratings import Rating, SYNTHETIC_RATINGS

LIKED = 4  # A rating of 4 stars or higher counts as a "like".


def rank_popular(
    events: tuple[Rating, ...], user_id: int, cutoff: int, leaky: bool = False
) -> list[int]:
    """Rank films for one user, most liked first.

    leaky=True is deliberately wrong: it also counts other people's ratings
    from after the cutoff. It exists only to show what leakage does.
    """
    past = [e for e in events if e.timestamp_utc < cutoff]

    # Only films someone had rated by the cutoff, minus ones this user has seen.
    seen = {e.movie_id for e in past if e.user_id == user_id}
    candidates = {e.movie_id for e in past} - seen

    # The user's own later ratings are the answer, so they are never counted.
    counted = [e for e in events if e.user_id != user_id] if leaky else past
    likes = Counter(e.movie_id for e in counted if e.rating >= LIKED)

    # Ties go to the lower film ID, so every run gives the same order.
    return sorted(candidates, key=lambda movie: (-likes[movie], movie))


def main() -> None:
    names = {2: "A", 3: "B", 4: "C"}
    for label, leaky in (("honest", False), ("leaky ", True)):
        ranking = rank_popular(SYNTHETIC_RATINGS, user_id=1, cutoff=10, leaky=leaky)
        print(f"{label}: {' > '.join(names[movie] for movie in ranking)}")


if __name__ == "__main__":
    main()
