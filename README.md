# Movie Recommendation Engine

Helps someone find a film they will enjoy, whether or not they know what they want. It runs on your own computer and uses MovieLens 32M.

## What works today

| App tab | What it does |
|---|---|
| Context | The problem, the data and what each tab shows |
| Collaborative filtering | Recommendations from films you pick, with a K selector and the calculation |
| Keyword matching | Finds films whose text contains your words |
| Semantic search: one embedding per film | Finds films closest in meaning, using local embeddings (bge-small) |
| Semantic search: chunk embeddings | The same, comparing passages of each description |
| Hybrid search | Combines keyword matching and chunk embeddings |

Not built yet: matrix factorisation and an LLM layer.

## Results so far

Validation window only; the test window has not been scored. Details and limits are in [docs/EVALUATION.md](docs/EVALUATION.md).

| Comparison | Users with at least one hit in the top 10 |
|---|---|
| Popularity, all 32M, 22,611 users | 72.5% |
| Popularity, 315 returning users in the 10k-user sample | 32.7% |
| 50 nearest neighbours, same 315 users | 47.9% |

On a first test of 24 searches, hybrid search put the right film in the top 5 13 times (MRR 0.41), against 9 for keyword matching (0.31). The test is small and mostly written by the AI assistant.

## Run it

Python 3.12. The data is not included: download MovieLens 32M from GroupLens, check its licence, and unzip into `data/local/ml-32m/`.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
python3 scripts/build_32m.py
python3 scripts/sample_32m.py
.venv/bin/streamlit run app.py
```

The two search tabs also need film descriptions. `scripts/add_descriptions.py` copies them from a private database that is not part of this repository, so those tabs do not work from a fresh copy. With that database in place:

```sh
python3 scripts/add_descriptions.py
.venv/bin/python -m scripts.embed
.venv/bin/python -m scripts.embed_chunks
```

Download all-MiniLM-L6-v2 and bge-small-en-v1.5 from Hugging Face once first; the code only reads the local cache.

## Evaluate and test

```sh
python3 -m recommender.evaluate --db data/local/movielens_sample_10k.sqlite
python3 -m recommender.neighbours --k 50
.venv/bin/python -m unittest -v
```

## Layout

- `app.py`: the app
- `recommender/`: popularity, neighbours, keyword and semantic search, scoring
- `scripts/`: build the database, sample it, add descriptions, embed them
- `tests/`: unit tests
- `evals/`: searches with known answers
- `docs/`: results, product decisions, data rules
- `data/local/`: private data, ignored by git
