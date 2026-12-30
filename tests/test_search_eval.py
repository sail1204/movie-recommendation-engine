import unittest

from recommender.keywords import words
from recommender.search_eval import rank_of, read_queries, summary


class SearchEvalTests(unittest.TestCase):
    def test_rank_and_summary(self):
        results = [(7, None), (8, None)]
        self.assertEqual((rank_of(8, results), rank_of(9, results)), (2, None))
        self.assertEqual(summary([1, 4, 30]), (1, 2, 4))

    def test_no_search_gives_away_its_title(self):
        for query, title in read_queries():
            name = words(title.rsplit("(", 1)[0])
            self.assertFalse(words(query) & name, title)


if __name__ == "__main__":
    unittest.main()
