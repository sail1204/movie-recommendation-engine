import unittest

from recommender.neighbours import recommend, similarity

# The lesson's table: 1 Inception, 2 Interstellar, 3 Titanic, 4 Arrival, 5 Notting Hill
LIKES = {"priya": {1, 2}, "sam": {1, 2, 4}, "alex": {3, 5}, "jo": {3, 5}}


class NeighbourTests(unittest.TestCase):
    def test_similarity(self):
        self.assertAlmostEqual(similarity(LIKES["priya"], LIKES["sam"]), 2 / 3)

    def test_sam_beats_the_popular_film(self):
        top = recommend("priya", LIKES, {1, 2}, [5, 3, 1, 2, 4], k=1)
        self.assertEqual(top[0], 4)


if __name__ == "__main__":
    unittest.main()
