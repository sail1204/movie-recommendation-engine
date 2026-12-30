from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from recommender.keywords import words
from recommender.search_eval import add_query, mrr, rank_of, read_queries, summary


class SearchEvalTests(unittest.TestCase):
    def test_rank_and_summary(self):
        results = [(7, None), (8, None)]
        self.assertEqual((rank_of(8, results), rank_of(9, results)), (2, None))
        self.assertEqual(summary([1, 4, 30]), (1, 2, 4))
        self.assertEqual(mrr([1, 2, None, 4]), 0.4375)

    def test_adding_a_search(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "q.csv"
        path.write_text("query,title")  # no newline, as a hand edit may leave it
        self.assertIsNone(add_query("a big shark, at sea", "Jaws (1975)", path))
        self.assertIn("already", add_query("A big shark, at sea", "Jaws (1975)", path))
        self.assertIn("jaws", add_query("jaws in water", "Jaws (1975)", path))
        self.assertIsNotNone(add_query("  the ", "Jaws (1975)", path))
        self.assertEqual(read_queries(path), [("a big shark, at sea", "Jaws (1975)")])

    def test_no_search_gives_away_its_title(self):
        for query, title in read_queries():
            name = words(title.rsplit("(", 1)[0])
            self.assertFalse(words(query) & name, title)


if __name__ == "__main__":
    unittest.main()
