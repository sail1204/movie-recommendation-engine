"""Cut each description into chunks and embed every chunk. Stored privately.

    .venv/bin/python -m scripts.embed_chunks
"""

import numpy as np
from sentence_transformers import SentenceTransformer

from recommender import chunks
from recommender.search import DATA, MODELS


def main() -> None:
    films = chunks.film_descriptions(DATA)
    model = SentenceTransformer(MODELS[chunks.MODEL][0], local_files_only=True)
    for size, overlap in chunks.SIZES.items():
        ids, parts, texts = [], [], []
        for film, title, genres, text in films:
            for part, piece in enumerate(chunks.split(text, size, overlap)):
                ids.append(film)
                parts.append(part)
                texts.append(f"{title}. {genres}. {piece}")  # each piece names its film
        cut = sum(len(tokens) > model.max_seq_length
                  for tokens in model.tokenizer(texts)["input_ids"])
        vectors = model.encode(texts, batch_size=64, normalize_embeddings=True)
        np.savez(chunks.chunks_file(DATA, size), ids=np.array(ids), parts=np.array(parts),
                 vectors=vectors)
        print(f"{size} words: {len(texts):,} chunks from {len(films):,} films, "
              f"{cut / len(texts):.1%} still too long", flush=True)


if __name__ == "__main__":
    main()
