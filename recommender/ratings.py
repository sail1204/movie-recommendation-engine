"""A rating event and the small synthetic timeline used by the tests."""

from dataclasses import dataclass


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
