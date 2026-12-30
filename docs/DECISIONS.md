# Product and architecture decision log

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
