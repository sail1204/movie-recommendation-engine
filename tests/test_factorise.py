import importlib.util
import unittest

READY = importlib.util.find_spec("numpy") is not None
# Two groups of taste: films 1-3 and films 4-6.
LIKES = {u: {1, 2, 3} for u in range(5)} | {u: {4, 5, 6} for u in range(5, 10)}


@unittest.skipUnless(READY, "needs the project environment: .venv/bin/python -m unittest")
class FactoriseTests(unittest.TestCase):
    def test_suggests_from_the_same_taste_group(self):
        from recommender.factorise import Model

        model = Model(LIKES, factors=4, penalty=0.1)
        self.assertEqual([film for film, _ in model.recommend({1, 2}, {1, 2}, top=1)], [3])

    def test_nothing_known_gives_nothing(self):
        from recommender.factorise import Model

        self.assertEqual(Model(LIKES, factors=2, rounds=1).recommend({99}, set()), [])


if __name__ == "__main__":
    unittest.main()
