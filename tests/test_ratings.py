from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from recommender.ratings import Rating, SYNTHETIC_RATINGS, main, read_ratings


class RatingsTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "ratings #?.sqlite"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE ratings(user_id, movie_id, rating, timestamp_utc)")
            db.executemany("INSERT INTO ratings VALUES (?, ?, ?, ?)", [
                (2, 1, 4.5, 1), (1, 2, 0.5, 1), (1, 1, 5, 1), (1, 3, 4, 0)
            ])

    def test_temporal_order_and_stable_ties(self):
        self.assertEqual(read_ratings(self.path), (
            Rating(1, 3, 4, 0), Rating(1, 1, 5, 1),
            Rating(1, 2, 0.5, 1), Rating(2, 1, 4.5, 1)
        ))

    def test_bad_rating_values(self):
        for value in (0, 0.75, 5.5, "4", float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Rating(1, 2, value, 1)

    def test_bad_schema(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("ALTER TABLE ratings RENAME TO old_ratings")
        with self.assertRaisesRegex(ValueError, "Missing ratings columns"):
            read_ratings(self.path)

    def test_duplicate_events(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO ratings VALUES (1, 1, 4, 2)")
        with self.assertRaisesRegex(ValueError, "unique"):
            read_ratings(self.path)

    def test_read_only_connection(self):
        def check_connection(*args, **kwargs):
            db = connect(*args, **kwargs)
            with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
                db.execute("DELETE FROM ratings")
            return db

        connect = sqlite3.connect
        with patch("recommender.ratings.sqlite3.connect", side_effect=check_connection):
            self.assertEqual(len(read_ratings(self.path)), 4)

    def test_missing_database_is_not_created(self):
        missing = self.path.with_name("missing.sqlite")
        with self.assertRaises(sqlite3.OperationalError):
            read_ratings(missing)
        self.assertFalse(missing.exists())

    def test_fixture_runs_without_sqlite(self):
        with (
            patch("recommender.ratings.sqlite3.connect", side_effect=AssertionError),
            patch("sys.argv", ["ratings.py"]),
            patch("builtins.print") as output,
        ):
            main()
        output.assert_called_once_with("synthetic fixture v1: 9 ratings")
        self.assertEqual([e.timestamp_utc for e in SYNTHETIC_RATINGS],
                         [1, 2, 3, 4, 8, 12, 13, 14, 15])
