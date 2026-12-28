import sqlite3
import unittest

from recommender.evaluate import evaluate
from recommender.ratings import SYNTHETIC_RATINGS, Rating


def database(events):
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE ratings(user_id, movie_id, rating, timestamp_utc)")
    db.executemany("INSERT INTO ratings VALUES (?, ?, ?, ?)", [
        (e.user_id, e.movie_id, e.rating, e.timestamp_utc) for e in events])
    return db


class EvaluateTests(unittest.TestCase):
    def test_counts_and_exclusions(self):
        result = evaluate(database(SYNTHETIC_RATINGS), 10, 100)
        # Film D is new after the cutoff, so it cannot be recommended.
        self.assertEqual(result["cold_likes_excluded"], 1)
        self.assertEqual((result["users"], result["new_users"]), (3, 2))

    def test_test_window_is_never_used(self):
        later = SYNTHETIC_RATINGS + (Rating(9, 4, 5, 200),)
        for leaky in (False, True):
            self.assertEqual(evaluate(database(later), 10, 100, leaky),
                             evaluate(database(SYNTHETIC_RATINGS), 10, 100, leaky))


if __name__ == "__main__":
    unittest.main()
