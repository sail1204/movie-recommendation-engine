import unittest

from recommender.keywords import build_index, search, words


class KeywordTests(unittest.TestCase):
    def test_common_words_are_ignored(self):
        self.assertEqual(words("A toy, and the Toy!"), {"toy"})

    def test_more_matches_win_then_popularity(self):
        texts = {1: words("toy alive"), 2: words("toy"), 3: words("toy"), 4: words("war")}
        found = search("a toy that comes alive", build_index(texts.items()), {3: 9})
        self.assertEqual([film for film, _ in found], [1, 3, 2])
        self.assertEqual(found[0][1], {"toy", "alive"})

    def test_no_shared_word_gives_nothing(self):
        self.assertEqual(search("submarine", build_index([(1, words("toy"))]), {}), [])


if __name__ == "__main__":
    unittest.main()
