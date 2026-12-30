# Backlog: Movie Recommendation Engine

## Done
- [x] Rating loader with a synthetic fixture and read-only database access
- [x] Popularity baseline with a time-based split and a leakage comparison
- [x] MovieLens 32M build and a 10,000-user sample
- [x] User-neighbour collaborative filtering, compared with popularity
- [x] Keyword matching and semantic search, with and without chunking
- [x] Local app, now with six tabs

## Next
- [x] First test set of 20 searches comparing keyword and semantic search
- [ ] Add searches written by the owner and other people
- [ ] Based on the results: compare both models, with and without titles
- [x] Hybrid search: keyword matching and chunk embeddings
- [ ] Ask about films: a language model answers from the search results (RAG)
- [x] Matrix factorisation, compared on the recommender scoreboard
- [ ] Score the test window once choices are frozen

## Before making it public
- [ ] Decide how others can run the search tabs without the private database
- [ ] Review data licences and Wikipedia attribution
- [ ] Check files and history for secrets and private data
