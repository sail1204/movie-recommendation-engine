import importlib.util
import unittest

READY = importlib.util.find_spec("sentence_transformers") is not None


@unittest.skipUnless(READY, "needs the project environment: .venv/bin/python -m unittest")
class SearchTests(unittest.TestCase):
    def test_closest_direction_wins(self):
        import numpy as np
        from recommender.search import nearest

        vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
        found = nearest(np.array([0.0, 1.0]), vectors, np.array([10, 20, 30]), top=2)
        self.assertEqual([film for film, _ in found], [20, 30])


if __name__ == "__main__":
    unittest.main()
