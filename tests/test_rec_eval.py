import importlib.util
import unittest

from recommender.neighbours import closest, recommend
from recommender.rec_eval import evaluate, ndcg, vote

LIKED_FILMS = {"a": {1, 2}, "b": {1, 2, 3}, "c": {4, 5}}


class RecEvalTests(unittest.TestCase):
    def test_ndcg_rewards_the_top(self):
        self.assertEqual(ndcg([7, 8], {7}), 1.0)
        self.assertLess(ndcg([8, 7], {7}), 1.0)
        self.assertEqual(ndcg([8], {7}), 0.0)

    def test_vote_matches_the_app_recommender(self):
        popular = [4, 1, 2, 3, 5]
        self.assertEqual(vote(closest("a", LIKED_FILMS, 1), LIKED_FILMS, {1, 2}, popular),
                         recommend("a", LIKED_FILMS, {1, 2}, popular, 1))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "needs the project environment")
    def test_scores_one_user(self):
        users, results = evaluate(LIKED_FILMS, LIKED_FILMS, {"a": {3}}, {1, 2, 3, 4, 5}, (1,))
        self.assertEqual(users, 1)
        self.assertEqual(results[1]["hit_rate"], 1.0)
        self.assertEqual(results[1]["ndcg"], 1.0)


if __name__ == "__main__":
    unittest.main()
