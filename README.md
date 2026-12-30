# Movie Recommendation Engine

**Status:** Rating loader, popularity baseline, time-based validation scoring and a user-neighbour recommender are implemented. Analysis uses MovieLens 32M (10,000-user sample for development); see [results](docs/EVALUATION.md). The test window is unscored. A local app with four tabs is included. Search by description has keyword matching and semantic search (local embeddings). No LLM layer yet. Data, file and catalogue notes below that mention the v3 database describe the earlier small kit, which holds the film descriptions.

## User problem
Help a viewer discover films suited to their history, current intent and preferences.

## What you learn
Popularity; content similarity; collaborative filtering; regularisation; matrix factorisation; dense embeddings; hybrid ranking; cold start; diversity; exploration/exploitation; time-aware evaluation.

## Proposed architecture
MovieLens events + licensed plot metadata → validation and temporal split → candidate generation → baseline / CF / semantic scoring → hybrid ranker → optional LLM intent parsing → explanations and UI.

## Proposed stack
Python, NumPy, SciPy, scikit-learn, SQLite, Sentence Transformers, FAISS; optional LLM API for intent; FastAPI and React or Streamlit. Keep the minimal baseline dependency-light before adding this full stack. Pin versions in a lockfile when implemented.

## Data and access
Private local database is included at `data/local/movie_recommendation_v3.sqlite`; original provenance and build scripts are beside it. Use read-only SQLite, historical timestamps and independent synthetic fixtures. 9,742 films, 610 users, 100,836 ratings, and 97.5% plot/overview coverage. Real data is not permitted in public repo by default; source-specific terms must be checked before a public demo.

## Interactive learning labs
• Popularity vs user-neighbour similarity vs item-neighbour similarity.
• Matrix factorisation: change latent dimension and regularisation; report held-out ranking quality.
• Semantic search: compare keywords and embedding neighbours; inspect cosine similarity.
• Hybrid ranker: vary weights and diversity; expose cold-start and missing text.
• Leakage switch: compare train-only popularity with a deliberately contaminated ranking while target user's held-out label remains hidden.
• Exploration bandit on simulated feedback only.

## Evaluation
NDCG@10, Recall@10, catalogue coverage, diversity, p95 latency; report eligible users, positives, excluded cold items, and text availability on the identical evaluation cohort. Do not infer preferences from absent ratings or claim live engagement lift.

## Failure handling
No ratings or sparse history → popularity/content fallback; missing plot → metadata fallback; failed LLM intent parsing → explicit filters; report each fallback separately.

## Product decision
When does personalisation materially improve rankings compared with popularity, and at what cost? Keep classical ranking central.

## Layout

- `recommender/`: rating loader, popularity ranking and scoring
- `tests/`: unit tests
- `scripts/`: build the 32M database and the 10k-user sample
- `data/local/`: private data, ignored by git

## Run the app

Needs the 10,000-user sample (see below). Runs on this computer only.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Four tabs: context, collaborative filtering from your own picks, keyword matching, and semantic search. For the two search tabs, also run `python3 scripts/add_descriptions.py` (needs the private older database) and `.venv/bin/python -m scripts.embed`. Download all-MiniLM-L6-v2 and bge-small-en-v1.5 from Hugging Face once first; the scripts only read the local cache.

## Getting started

Download MovieLens 32M from GroupLens (check its licence), unzip into `data/local/ml-32m/`, then:

```sh
python3 scripts/build_32m.py
python3 scripts/sample_32m.py
python3 -m recommender.evaluate --db data/local/movielens_sample_10k.sqlite
python3 -m recommender.neighbours --k 50
```

From this project directory, run with Python 3.12 and its standard library.

```sh
python3 -m recommender.ratings
python3 -m unittest -v
```

The default command loads nine synthetic rating events. To check the optional private data path, run `python3 -m recommender.ratings --db data/local/movie_recommendation_v3.sqlite`. Both sources supply the same typed rating events for the upcoming temporal evaluation.

## Portfolio-ready definition
- A working product on synthetic or otherwise approved data; visible concept labs with controls.
- Baseline-vs-alternative evaluation with measured results and limits.
- README, architecture, tests, reproducible run workflow, data/model provenance and a product decision record.
- Public repository content reviewed before release; no secrets, protected datasets or confidential work.
