# Product and architecture decision log

## 2026-12-28 · Use one rating event contract for both sources

The default source is a fixed synthetic timeline, so anyone can run the project without the private database. The optional SQLite adapter opens the source read-only and selects explicit events in timestamp order. Using the catalogue view would expose all-time aggregates that could leak future information into a historical evaluation.

Both paths return the same typed events. The adapter loads the events into memory for simplicity. Revisit streaming if a larger dataset makes memory or startup time a constraint. See [input verification](EVALUATION.md#results) for the measured counts.

## 2026-12-28 · Onboard new users with 5 picks, then personalise as they go

- Problem: new users have no history, so neighbours cannot help them.
- Alternatives: popular films only; 20 picks up front; 5 picks, popular films, then learn from later likes (chosen).
- Evidence (10k sample, validation window, 292 returning users with 20+ earlier likes, k=50, one random draw of picks): hit rate 34.6% at 1 pick, 34.6% at 5, 41.8% at 20; popularity 30.8%.
- Decision (owner): ask for 5 picks, show popular films first, keep learning from likes.
- Not measured: how many people finish onboarding, picks between 5 and 20, real new users (this imitates them with past likes), and the point at which to switch from popular films to neighbours.
- Reverse if: many people skip or abandon the 5 picks, or later likes do not accumulate.

## Template
- Date and decision title:
- Customer problem and hypothesis:
- Alternatives, including simplest viable baseline:
- Dataset / fixture, versions and evaluation method:
- Measured quality, latency and cost (or not measured):
- Safety, privacy, data licensing and failure modes:
- Decision and rationale:
- What would cause us to reverse it:
- Evidence links / commit:
