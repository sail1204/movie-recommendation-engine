import unittest

from recommender.ratings import Rating


class RatingTests(unittest.TestCase):
    def test_bad_values_are_rejected(self):
        for value in (0, 0.75, 5.5, "4", float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Rating(1, 2, value, 1)
        with self.assertRaises(ValueError):
            Rating(1, "2", 4, 1)


if __name__ == "__main__":
    unittest.main()
