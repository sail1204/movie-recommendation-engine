# Evaluation plan

## Target measures
NDCG@10, Recall@10, catalogue coverage, diversity, p95 latency; report eligible users, positives, excluded cold items, and text availability on the identical evaluation cohort. Do not infer preferences from absent ratings or claim live engagement lift.

## Required reporting
Use a frozen test fixture or explicit held-out split. Include run date, version/commit, seed, model version/configuration, dataset version, test eligibility/candidate counts when applicable, metrics with units, latency percentile definitions and any cost assumption. For model-based judges, inspect a sample against human labels. Compare alternatives on the same inputs and budgets; distinguish synthetic demo from real permitted-data results. Report uncertainty and exclusions. Never make up numbers.

## Baselines
Start with a deterministic baseline. Only add more complexity after measuring the baseline and documenting why the comparison matters.

## Results
## MovieLens 32M and 10k-user sample (2026-12-28)

Development uses 10,000 users drawn at random (seed 42) with all their ratings: 1,551,914 ratings, 30,839 films. Build with `python3 scripts/build_32m.py`, then `python3 scripts/sample_32m.py`. Score with `python3 -m recommender.evaluate` (full) or `python3 -m recommender.evaluate --db data/local/movielens_sample_10k.sqlite`. Cutoffs are the 80th and 90th percentile rating timestamps. A like is a rating of 4 or more; candidates are films rated before the window, minus those the user had rated. Each dataset has its own 80/90 percentile cutoffs, so windows differ slightly. Test windows not scored.

| Train-only popularity, validation | Full 32M | 10k sample |
|---|---:|---:|
| Window start / end (UTC date) | 2018-10-03 / 2020-11-05 | 2018-08-04 / 2020-11-27 |
| Eligible users | 22,611 | 1,163 |
| of which no earlier ratings | 16,183 | 848 |
| Users with a hit in top 10 | 16,399 (72.5%) | 850 (73.1%) |
| Recall@10 | 0.063 | 0.065 |
| NDCG@10 | 0.304 | 0.306 |
| Distinct films shown / candidates | 297 / 50,977 | 142 / 20,705 |

Files moved into folders on 2026-12-28. Commands recorded in earlier entries as `python3 name.py` now run as `python3 -m recommender.name` from the project folder.

## Neighbour recommender, first comparison (2026-12-28)

`python3 -m recommender.neighbours --k N` on the 10k sample, validation window, run by the owner. User-based, Jaccard similarity on liked films, weighted votes, gaps filled by popularity. Returning users only (315).

| Model | Users with a hit in top 10 |
|---|---:|
| Popularity | 103 (32.7%) |
| Neighbours, k=1 | 102 (32.4%) |
| Neighbours, k=50 | 151 (47.9%) |
| Neighbours, k=500 | 133 (42.2%) |

Only hit rate and three values of k were measured. No uncertainty estimate, full-data run or test-window score yet.

## Description coverage on MovieLens 32M (2026-12-29)

`python3 scripts/add_descriptions.py` copied 9,234 of 9,494 described films from the older database, requiring the MovieLens ID and IMDb number to agree. Coverage in the 10k sample: 8,999 of 30,839 rated films (29%), 94% of ratings, and 3,959 of 4,184 films with 20 or more likes (95%). Among those liked films by release year: up to 2009, 99%; 2010–2018, 90%; 2019–2023, 0 of 99. Source pages are kept with each text; Wikipedia-derived text carries attribution and share-alike terms.

## Embeddings, first look (2026-12-29)

`python -m scripts.embed` (sentence-transformers 6.3.0) embedded 9,234 described films from title, genres and description. Longer than the model limit and cut short: all-MiniLM-L6-v2 (256 tokens) 76%, bge-small-en-v1.5 (512 tokens) 60%. One informal query, "a space story about a father and daughter": bge placed Interstellar fifth; MiniLM's top five leaned to father and daughter comedies. One query is not an evaluation.

## Search: keyword against embeddings, first test (2026-12-30)

`.venv/bin/python -m recommender.search_eval` on 20 searches in `evals/search_queries.csv`, each with one right film, over 9,234 described films. No search uses a word from its title. All three methods read the same title, genres and description.

| Method | Right film first | Right film in top 5 | Median rank |
|---|---:|---:|---:|
| Keyword matching | 5 | 9 | 17.5 |
| all-MiniLM-L6-v2 | 4 | 7 | 15.5 |
| bge-small-en-v1.5 (used in the app) | 3 | 7 | 29 |

The right film was in the top 5 of keyword matching or bge for 12 of 20. That counts two lists of five, so it is an upper limit for a hybrid, not a hybrid result.

Limits: the searches were written by the AI assistant, not by users; 20 is too few to separate 9 from 7; only one film counts as right; words shared with descriptions were not controlled, which can favour keyword matching.

Four searches were reworded after an early run because they used a title word. Scores moved a lot: with "young lion", bge ranked The Lion King first; with "young big cat", 110th. Results depend heavily on wording.

### With three searches by the owner (2026-12-30)

23 searches: the 20 above and 3 written by the owner, wording unchanged (film titles corrected to match the database).

| Method | Right film first | Right film in top 5 | Median rank |
|---|---:|---:|---:|
| Keyword matching | 5 | 9 | 24 |
| all-MiniLM-L6-v2 | 4 | 7 | 23 |
| bge-small-en-v1.5 | 3 | 7 | 33 |

None of the owner's three reached the top 5 in any method. The Shawshank Redemption ranked 1st in keyword matching with the assistant's wording and 117th with the owner's.

### 24 searches, with MRR (2026-12-30)

One more owner search added through the app: "a man saves dying children" for Schindler's List. MRR (mean reciprocal rank) is now the single score for comparing versions.

| Method | MRR | Right film first | Right film in top 5 | Median rank |
|---|---:|---:|---:|---:|
| Keyword matching | 0.31 | 5 | 9 | 28.5 |
| all-MiniLM-L6-v2 | 0.24 | 4 | 7 | 27 |
| bge-small-en-v1.5 | 0.19 | 3 | 7 | 33 |

The new search ranked beyond 1,000th in every method. Too few searches to choose a model.

## Chunked embeddings (2026-12-30)

`.venv/bin/python -m scripts.embed_chunks`, then `.venv/bin/python -m recommender.search_eval`. bge-small, same 24 searches. Each chunk carries the film's title and genres; a film scores by its best chunk. No chunk exceeded the model's limit.

| Setup | Chunks | MRR | Right film first | In top 5 | Median rank |
|---|---:|---:|---:|---:|---:|
| No chunking | 9,234 | 0.19 | 3 | 7 | 33 |
| 100 words, 20 shared | 61,307 | 0.15 | 1 | 7 | 28.5 |
| 200 words, 40 shared | 32,096 | 0.24 | 3 | 9 | 14.5 |
| 300 words, 50 shared | 22,212 | 0.20 | 2 | 10 | 26 |
| Keyword matching | — | 0.31 | 5 | 9 | 28.5 |

200 words is the best of the three by MRR and median rank; keyword matching still leads on MRR. With 24 searches, and a size picked on the same searches it is scored on, the gains may not hold on new ones. MiniLM was not tried with chunks.

## Hybrid search (2026-12-30)

Reciprocal rank fusion (k = 60, the usual default, not tuned) of keyword matching and 200-word chunk embeddings. Same 24 searches.

| Method | MRR | Right film first | In top 5 | Median rank |
|---|---:|---:|---:|---:|
| Hybrid | 0.41 | 7 | 13 | 3.5 |
| Keyword matching | 0.31 | 5 | 9 | 28.5 |
| 200-word chunks | 0.24 | 3 | 9 | 14.5 |

The best result so far on all four measures. Some films do worse than in their better list, for example The Lion King (65th with 300-word chunks, 352nd hybrid). The chunk size was chosen on these same searches, so expect a smaller gain on new ones.

## Recommender scoreboard (2026-12-30)

`python3 -m recommender.rec_eval`: the 10k sample, validation window, 315 returning users, 10 films each. Jaccard similarity on liked films.

| Method | Hit rate | Recall@10 | NDCG@10 | Different films shown |
|---|---:|---:|---:|---:|
| Popular films | 32.7% | 0.036 | 0.087 | 142 |
| 5 similar people | 39.7% | 0.039 | 0.107 | 599 |
| 50 similar people | 47.9% | 0.059 | 0.138 | 327 |
| 500 similar people | 42.2% | 0.049 | 0.122 | 208 |

50 is best of these on hit rate, recall and NDCG. Fewer neighbours show more variety; popularity shows the least. No uncertainty estimate; test window unscored.

## Matrix factorisation (2026-12-30)

Implicit alternating least squares on likes, 10 rounds, seed 42, same 315 users. Eight settings were tried on this window:

| Numbers | Penalty | Like weight | Hit rate | Recall@10 | NDCG@10 | Films shown |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 10 | 10 | 46.7% | 0.056 | 0.135 | 638 |
| **32** | **10** | **10** | **54.6%** | **0.070** | **0.145** | **759** |
| 64 | 10 | 10 | 53.0% | 0.069 | 0.144 | 851 |
| 32 | 100 | 10 | 51.7% | 0.062 | 0.149 | 630 |
| 32 | 1 | 10 | 53.3% | 0.070 | 0.144 | 772 |
| 32 | 10 | 1 | 51.4% | 0.062 | 0.147 | 517 |
| 32 | 10 | 40 | 43.2% | 0.051 | 0.114 | 1,123 |
| 128 | 50 | 10 | 54.3% | 0.073 | 0.146 | 799 |

The app uses 32, 10, 10. Against 50 similar people (47.9%, 0.059, 0.138, 327) it is ahead on all four. The settings were chosen on the window they are scored on, and three values of k were tried against eight settings here, so the gap is probably flattering. The NDCG gain is small.

## Memory, for hosting (2026-12-30)

Peak memory of the app on a Mac after opening every tab, measured with Streamlit's test runner. Search scores were unchanged.

| Setup | Peak |
|---|---:|
| Before: PyTorch, both models, word sets per film | 1,235 MB |
| `LIGHT=1`: ONNX Runtime, bge and 200-word chunks only | 1,077 MB |
| Plus a word-to-films index for keyword search and one copy of the descriptions | 836 MB |

The model itself is still about 300 MB. A compressed (int8) model is untried and would need the scores checked again. Linux may differ.
