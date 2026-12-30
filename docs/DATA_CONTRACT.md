# Data: sources, rules and terms

## What the project uses

| File in `data/local/` | What it is | Made by |
|---|---|---|
| `movielens_32m.sqlite` | 32M ratings, films, links and tags | `scripts/build_32m.py` |
| `movielens_sample_10k.sqlite` | 10,000 users drawn at random (seed 42) with all their ratings | `scripts/sample_32m.py` |
| `descriptions.sqlite` | Descriptions for about 9,200 films, matched on MovieLens ID and IMDb number | `scripts/add_descriptions.py` |
| `embeddings_*.npz` | One embedding per described film | `scripts/embed.py` |
| `chunks_*.npz` | One embedding per passage, at three chunk sizes | `scripts/embed_chunks.py` |
| `movie_recommendation_v3.sqlite` | Older database, used only as the source of descriptions | Not rebuildable from this repository |

Ratings are 0.5 to 5 stars with a time in Unix seconds, one per user and film.

## Scoring rules

- Split by time. Use only events before the window to count popularity and each user's history. Validation is for choosing; the test window is scored once, at the end.
- A like is 4 stars or more. A missing rating is not a dislike.
- Candidates are films rated before the window, minus those the user had rated. Ties go to the lower film ID.

## Terms and credits

- **MovieLens:** research use; no commercial or revenue-bearing use without GroupLens permission; redistribution only under the same conditions; no implied endorsement. Harper, F. M. and Konstan, J. A. (2015). The MovieLens Datasets: History and Context. ACM TiiS 5(4). The licence is in `data/local/ml-32m/`.
- **Film descriptions:** text from Wikipedia, under Creative Commons Attribution-ShareAlike, gathered from the CMU Movie Summary Corpus (Bamman, O'Connor and Smith, ACL 2013), Wikipedia Movie Plots (jrobischon, Kaggle, 2018) and Wikipedia article introductions. Each description keeps a link to its source page.

## Publication

All of `data/local/` is private and ignored by git. Do not publish data, descriptions or embeddings until the terms have been reviewed for that use.
