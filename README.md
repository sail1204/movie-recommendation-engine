# Movie Recommendation Engine

Helps someone find a film they will enjoy, whether they want suggestions based on their taste or can only describe the film they have in mind. It is a small, working product built to learn how recommendation and search systems work, and to measure each step before adding the next. It runs on your own computer.

## The app

| Group | Tab | What it does |
|---|---|---|
| | Context | The problem, the data and what each tab shows |
| Search | Keyword matching | Finds films whose text contains your words |
| Search | Semantic search: one embedding per film | Finds films closest in meaning, with a primer on embeddings |
| Search | Semantic search: chunk embeddings | Compares passages, shows the one that matched and how text is cut |
| Search | Hybrid search | Combines keyword matching and chunk embeddings, with the calculation |
| Recommendation | Collaborative filtering: similar people | Recommendations from films you pick, with a K selector and the calculation |
| Recommendation | Collaborative filtering: matrix factorisation | Recommendations from taste numbers learned from the ratings |

The search tabs have an **Evaluations** view where you can add a search and see how each method ranks the right film.

## Screenshots

**Context: the problem and what each tab shows**

![Context tab with the problem and the data, and tabs grouped into Search and Recommendation](docs/images/context.jpg)

**Recommendations from similar people**

![Five picked films and recommendations, each showing how many of 50 similar people liked it](docs/images/similar-people.jpg)

**Recommendations from matrix factorisation, for the same five films**

![The same five picked films and recommendations with a match score](docs/images/matrix-factorisation.jpg)

**How the recommenders compare**

![Scoreboard of popularity, similar people and matrix factorisation](docs/images/recommender-scores.jpg)

**How the searches compare**

![Scores for hybrid, keyword and chunk embedding search](docs/images/search-scores.jpg)

## Results

### Search

24 searches, each with one right film, over 9,234 described films. MRR (mean reciprocal rank) averages 1 ÷ the right film's position: 1.0 means always first.

| Method | MRR | Right film in top 5 | Median rank |
|---|---:|---:|---:|
| One embedding per film (bge-small) | 0.19 | 7 of 24 | 33 |
| Chunk embeddings, 200 words | 0.24 | 9 of 24 | 14.5 |
| Keyword matching | 0.31 | 9 of 24 | 28.5 |
| **Hybrid** | **0.41** | **13 of 24** | **3.5** |

Keyword matching beat the first version of semantic search. Chunking narrowed the gap, and combining the two beat both.

**Read with care:** the set is small, 20 of the searches were written by the AI assistant that helped build the project, and the chunk size was chosen on these same searches.

### Recommendations

Share of users who later liked at least one of the 10 films suggested (validation window):

| Method | Users scored | Hit rate |
|---|---|---:|
| Popularity | 22,611, all of MovieLens 32M | 72.5% |
| Popularity | 315 returning users, 10,000-user sample | 32.7% |
| 50 nearest neighbours | the same 315 users | 47.9% |
| **Matrix factorisation** | the same 315 users | **54.6%** |

Matrix factorisation also showed the widest variety: 759 different films across those users, against 327 for 50 neighbours and 142 for popularity. Its settings were chosen from 8 tried on this same window, so its figure is optimistic.

The test window has not been scored. Details and limits: [docs/EVALUATION.md](docs/EVALUATION.md). Product decisions, including how to treat new users: [docs/DECISIONS.md](docs/DECISIONS.md).

## Concepts covered

| Area | Concepts |
|---|---|
| Recommendations | Popularity baseline, user-based collaborative filtering, Jaccard similarity, nearest neighbours, matrix factorisation, cold start, onboarding, sparse data |
| Honest evaluation | Time-based split, data leakage, baselines, hit rate, recall, NDCG, MRR, median rank |
| Search | Keyword matching, embeddings, cosine similarity, semantic search, token limits, chunking with overlap, hybrid search, reciprocal rank fusion |

## Technologies

| Purpose | Used |
|---|---|
| Language | Python 3.12 |
| App | Streamlit |
| Data storage | SQLite |
| Embedding models | bge-small-en-v1.5 (used by the app) and all-MiniLM-L6-v2 (for comparison), run locally |
| Model engine | ONNX Runtime in the app; sentence-transformers to embed the films |
| Vector search | NumPy, comparing every vector |
| Tests | unittest |

Versions are pinned in [requirements.txt](requirements.txt), which runs the app, and [requirements-build.txt](requirements-build.txt), which also makes the embeddings.

## How search works

```mermaid
flowchart LR
    D[Film descriptions] --> C[Chunks] --> E[Embeddings]
    Q[Your description] --> K[Keyword ranking]
    Q --> M[Meaning ranking]
    D --> K
    E --> M
    K --> F[Reciprocal rank fusion] --> R[Top 5 films]
    M --> F
```

## Data

- **Ratings:** [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/) from GroupLens: about 200,000 people and 1995 to 2023. The app uses a random sample of 10,000 people, about 1.55 million ratings.
- **Descriptions:** text from Wikipedia for about 9,200 films. None for films released after 2018.

No data is included in this repository. Sources, credits and licence terms are in [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md). MovieLens does not allow commercial use without permission.

## Run it

Download MovieLens 32M, check its licence, and unzip it into `data/local/ml-32m/`. Then:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements-build.txt
python3 scripts/build_32m.py
python3 scripts/sample_32m.py
.venv/bin/streamlit run app.py
```

The Context and both Collaborative filtering tabs work from this. **The search tabs need film descriptions**, which `scripts/add_descriptions.py` copies from a private database that is not part of this repository, so they do not work from a fresh copy. With that database in place, download the two models from Hugging Face once, then:

```sh
python3 scripts/add_descriptions.py
.venv/bin/python -m scripts.embed
.venv/bin/python -m scripts.embed_chunks
```

### A smaller version for hosting

```sh
LIGHT=1 .venv/bin/streamlit run app.py
```

This keeps one model and one chunk size, and hides the form for adding searches. Peak memory fell from 1,235 MB to 836 MB on a Mac, with search scores unchanged.

## Evaluate and test

```sh
.venv/bin/python -m recommender.search_eval
python3 -m recommender.evaluate --db data/local/movielens_sample_10k.sqlite
python3 -m recommender.neighbours --k 50
.venv/bin/python -m recommender.rec_eval
.venv/bin/python -m unittest
```

## Layout

- `app.py`: the app
- `recommender/`: popularity, neighbours, the four searches and scoring
- `scripts/`: build and sample the data, add descriptions, make embeddings
- `evals/`: searches with known answers
- `tests/`: unit tests
- `docs/`: results, product decisions, data rules

## Not built yet

A recommender that also uses film descriptions, re-ranking, a language model that answers from the search results (the generation half of RAG), and a public demo. See [BACKLOG.md](BACKLOG.md).
