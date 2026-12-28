import unittest

from recommender.popularity import rank_popular
from recommender.ratings import SYNTHETIC_RATINGS

READER, FILM_A, FILM_B, FILM_C = 1, 2, 3, 4
CUTOFF = 10


class LeakageTests(unittest.TestCase):
    # The reader goes on to like film B after the cutoff. That is the answer.

    def test_honest_ranking_misses(self):
        ranking = rank_popular(SYNTHETIC_RATINGS, READER, CUTOFF)
        self.assertEqual(ranking, [FILM_A, FILM_B, FILM_C])

    def test_leaky_ranking_looks_right(self):
        ranking = rank_popular(SYNTHETIC_RATINGS, READER, CUTOFF, leaky=True)
        self.assertEqual(ranking, [FILM_B, FILM_A, FILM_C])


if __name__ == "__main__":
    unittest.main()
