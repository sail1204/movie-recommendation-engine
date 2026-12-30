import importlib.util
import unittest

READY = importlib.util.find_spec("numpy") is not None


@unittest.skipUnless(READY, "needs the project environment: .venv/bin/python -m unittest")
class ChunkTests(unittest.TestCase):
    def test_pieces_overlap_and_cover_everything(self):
        from recommender.chunks import split

        text = "a b c d e f g h i"
        self.assertEqual(split(text, 4, 1), ["a b c d", "d e f g", "g h i"])
        self.assertEqual(split("a b c d", 4, 1), ["a b c d"])
        self.assertEqual(split("a", 4, 1), ["a"])
        with self.assertRaises(ValueError):
            split(text, 4, 4)

    def test_a_film_is_ranked_by_its_best_chunk(self):
        import numpy as np
        from recommender.chunks import best_per_film

        ids = np.array([10, 10, 20])
        vectors = np.array([[0.0, 1.0], [1.0, 0.0], [0.6, 0.8]])
        self.assertEqual(best_per_film(np.array([1.0, 0.0]), vectors, ids), [(10, 1), (20, 2)])


if __name__ == "__main__":
    unittest.main()
