# Evaluation plan

## Target measures
NDCG@10, Recall@10, catalogue coverage, diversity, p95 latency; report eligible users, positives, excluded cold items, and text availability on the identical evaluation cohort. Do not infer preferences from absent ratings or claim live engagement lift.

## Required reporting
Use a frozen test fixture or explicit held-out split. Include run date, version/commit, seed, model version/configuration, dataset version, test eligibility/candidate counts when applicable, metrics with units, latency percentile definitions and any cost assumption. For model-based judges, inspect a sample against human labels. Compare alternatives on the same inputs and budgets; distinguish synthetic demo from real permitted-data results. Report uncertainty and exclusions. Never make up numbers.

## Baselines
Start with a deterministic baseline. Only add more complexity after measuring the baseline and documenting why the comparison matters.

## Results
Issue 01 input verification used Python 3.12.6 and SQLite 3.45.3 with no third-party dependencies.

- `python3 -m unittest -v` passed all seven tests.
- `python3 ratings.py` loaded nine events from synthetic fixture v1.
- `python3 ratings.py --db data/local/movie_recommendation_v3.sqlite` loaded 100,836 rating events from the private v3 database.

The fixture is fixed and uses no random seed. The synthetic cutoff of 10 is reserved for the ranking experiment. This run checked ingestion only. Real-data cutoffs, ranking metrics, latency and cost have yet to be measured.

## Popularity baseline, validation window (2026-12-28)

Command: `python3 -m recommender.evaluate` (Python 3.12.6, private v3 database, no seed, no commit yet). Cutoffs are the 80th and 90th percentile rating timestamps: validation runs from 2016-03-22T08:26:11Z to 2017-06-21T07:17:30Z, end excluded. The test window from that date on has not been scored.

A like is a rating of 4 or more. Candidates are films rated before the validation start, minus those the user had already rated. The ranking is frozen at that date.

| Measure | Train-only | Leaky |
|---|---:|---:|
| Users with at least one hit in top 10 (of 62) | 42 | 43 |
| Recall@10 | 0.064 | 0.071 |
| NDCG@10 | 0.309 | 0.318 |
| Distinct films shown (of 7,867) | 60 | 61 |

62 eligible users, 41 of them with no earlier ratings; 4,810 liked films; 388 likes excluded because the film was new. Users with no liked candidate are not scored. Latency and cost not measured. This is a small cohort, with no uncertainty estimate.

## MovieLens 32M and 10k-user sample (2026-12-28)

From this date analysis uses MovieLens 32M; the results above are from the older small database. Development uses 10,000 users drawn at random (seed 42) with all their ratings: 1,551,914 ratings, 30,839 films. Build with `python3 scripts/build_32m.py`, then `python3 scripts/sample_32m.py`. Score with `python3 -m recommender.evaluate` (full) or `python3 -m recommender.evaluate --db data/local/movielens_sample_10k.sqlite`. Same rules and popularity model as above; no commit yet. Each dataset has its own 80/90 percentile cutoffs, so windows differ slightly. Test windows not scored.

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
