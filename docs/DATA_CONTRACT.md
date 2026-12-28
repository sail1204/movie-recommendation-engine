# Recommendation Lab — data contract and first evaluation

## Verified local kit
The private database is at `data/local/movie_recommendation_v3.sqlite`, with original README, source attribution and ingestion scripts in the same folder. It contains 9,742 movies, 610 pseudonymous users, 100,836 explicit MovieLens ratings and 3,683 tags. 8,258 full plots + 1,236 overviews = 9,494 films with plot/overview (97.5%). Historic 1996–2018 ratings; not a current catalogue. Data preparation passed SQLite integrity and foreign-key checks.

- `ratings(user_id, movie_id, rating, timestamp_utc)`: rating 0.5–5, Unix seconds, unique user/movie.
- `movies(movie_id,title_raw,title,release_year,genres_raw)`: catalogue metadata.
- `movie_genres(movie_id,genre_id)`, `genres(genre_id,name)`: many-to-many categories.
- `movie_links(movie_id,imdb_id,tmdb_id)`: external IDs.
- `movie_catalog`: joined descriptive view; **all-time rating_count and average_rating are not training features**.
- `semantic_catalog`: title, genres, plot, overview, user tags and semantic coverage; beware retrospective metadata and future tags.
- Source/coverage: `data/local/README.md`, `coverage.json`, source license files and exact source tables.

## Inspect without modifying database
```python
import sqlite3
from pathlib import Path
p = Path("data/local/movie_recommendation_v3.sqlite").resolve()
with sqlite3.connect(p.as_uri() + "?mode=ro", uri=True) as db:
    print(db.execute("SELECT COUNT(*) FROM ratings").fetchone())
    print(db.execute("PRAGMA table_info(ratings)").fetchall())
```

## First baseline protocol
1. Freeze global validation and test cutoffs and report them in UTC. Use only events before the relevant window to compute popularity and seen history; validation for tuning, test only at the end. No future ratings from any users.
2. Define relevance as explicit rated >=4 stars within held-out window; missing feedback is not dislike. Define warm candidates as movie IDs observed before the cutoff, excluding user's previously rated items. Log eligible users, positives and excluded cold items. Stable ID tie-break; keep identical candidates across models.
3. Compare Recall@10, NDCG@10 and coverage, including no-positive users handling. For future content retrieval compare full eligible cohort and fixed text-available subset separately. Document as-of metadata limits.
4. Show one synthetic counterexample where only other viewers' future ratings contaminate popularity and appear to improve Hit@1. Keep the target test rating hidden in both variants. Synthetic scores are not real-data results.

## Minimal synthetic fixture (illustrative)
| user | movie | rating | time |
|---|---|---:|---:|
| reader | seed | 5 | 1 |
| alice | A | 5 | 2 |
| bob | A | 4 | 3 |
| carol | B | 4 | 4 |
| dana | C | 2 | 8 |
| reader | B | 5 | 12 |
| eve | B | 5 | 13 |
| fred | B | 5 | 14 |
| grace | D | 5 | 15 |

Cutoff = 10. Warm candidates A/B/C, excluding seed. Clean popularity ranking A/B/C (Hit@1=0). Contaminated popularity uses future events of other users, not the target test label: B/A/C (Hit@1=1). D is excluded from both as not warm. Write this test before running the real dataset.

## Source and publication
MovieLens development/research terms require checking commercial/revenue-bearing use. Enriched Wikipedia sources carry independent attribution and share-alike requirements. Put only approved code, synthetic fixtures and source pointers in public GitHub; the entire `data/local/` directory (original files, database, source licenses, source text, catalog sample) is private and ignored. Do not publish derived embeddings or trained factors until licence review. Public demo can use synthetic data. Keep this document descriptive; do not redistribute the dataset through the repository.
