# Development backlog — Movie Recommendation Engine

**Completed separately:** private data collection/enrichment, integrity verification and documentation. No recommendation models yet.

## Issue 01 · Synthetic fixture + read-only adapter
- [x] Implement the synthetic event fixture and schema-aware read-only SQLite adapter.
- [x] Test the input contract, rating values, deterministic ordering, read-only execution and fixture independence.
- [x] Document both data sources and verify the ignore rules in a temporary Git repository.
- Suggested commit: `chore: add synthetic ratings fixture and read-only data contract`

## Issue 02 · Train-only popularity baseline and temporal evaluation
- [ ] Freeze and record global validation/test cutoffs; implement train-only popularity (rating ≥4), candidate pool observed before cutoff, remove seen items, stable ID tie-break.
- [ ] Compare clean vs intentionally leaky variant on the synthetic timeline (clean Hit@1 0; leaky Hit@1 1; same candidates, target label hidden in both).
- [ ] Report real Recall@10, NDCG@10 and coverage only after running actual evaluation. Include test window, eligible users, positives and cold exclusions.
- [ ] Record test commands, results, limitations and product decision. Show a first lab explaining why future-event leakage is invalid.
- Suggested commits: `feat: add train-only popularity and temporal split`, `test: prevent future-event leakage in ranking`, `docs: record reproducible baseline and limits`

## Subsequent milestones
- [ ] **03 · Implement collaborative filtering and latent-factor model.**
- [ ] **04 · Implement embedding retrieval and hybrid ranker; show missing-text fallback.**
- [ ] **05 · Add LLM intent adapter, explanations and interactive controls.**
- [ ] **06 · Evaluate models on shared cohorts; report metrics, trade-offs and bias.**
- [ ] **07 · Package synthetic demo, CI, documentation and product decision record.**

## Agent handoff
Read AGENTS.md, README.md, docs/DATA_CONTRACT.md and this backlog. Implement Issues 01 and 02 as independent, reviewable changes when requested. Keep real data read-only, evaluation honest and public Git clean. No commits/pushes without the owner's direction. No LLM dependency until the ranking baseline is reproducible.
