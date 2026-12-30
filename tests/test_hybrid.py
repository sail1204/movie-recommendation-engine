import unittest

from recommender.hybrid import fuse


class HybridTests(unittest.TestCase):
    def test_good_in_both_beats_best_in_one(self):
        words = [(1, None), (2, None)]
        meaning = [(3, None), (2, None)]
        self.assertEqual([film for film, _ in fuse(words, meaning)], [2, 1, 3])

    def test_scores_add_up(self):
        self.assertAlmostEqual(fuse([(7, None)], [(7, None)], k=60)[0][1], 2 / 61)


if __name__ == "__main__":
    unittest.main()
