import importlib.util
import unittest

READY = all(importlib.util.find_spec(name) for name in ("onnxruntime", "sentence_transformers"))


@unittest.skipUnless(READY, "needs the project environment and the downloaded model")
class EncoderTests(unittest.TestCase):
    def test_matches_sentence_transformers(self):
        import numpy as np
        from sentence_transformers import SentenceTransformer
        from recommender.encoder import Encoder, REPO

        texts = ["a toy comes alive", "word " * 900]  # the second is cut off
        try:
            ours, theirs = Encoder(), SentenceTransformer(REPO, local_files_only=True)
        except OSError:
            self.skipTest("model not downloaded")
        expected = theirs.encode(texts, normalize_embeddings=True)
        np.testing.assert_allclose(ours.encode(texts), expected, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
