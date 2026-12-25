# Never Pay Twice — governed shared memory for multi-agent crews

**ContextCon entry, Theme 08: Token Efficiency.**
Remember right, forget right, correct what's wrong, abstain when
unsure — and never pay the same context tokens twice.

> **Judge in 60 seconds:** `python3 -m src.experiment` and
> `python3 -m src.governance` replay both benchmarks offline, no key
> needed. Live results (real Meko + Gemini, 2026-12-25) first; offline
> simulation below labelled as such.

## The problem, measured

In a prior real experiment (60 agent runs, full traces published), a
gift-shopping agent that re-stuffed its history into every prompt
burned **14,208 input tokens/run at 100% accuracy**; write-once /
retrieve-the-slice cut it to **1,430 (-89.9%), accuracy unchanged**.
This project ports that onto Meko as the shared context layer for a
three-agent crew (Researcher / Shopper / Support) — and adds the
governance shared memory needs when the world changes: prices move,
preferences get corrected, agents disagree, and some questions have
no answer in memory.

## Results (LIVE — real Meko Cloud + Gemini, 2026-12-25)

3 rounds, fresh datapack per round, 25 tasks/round, 60 facts, k=3.
Prompt tokens from API usage; write tokens (885/round) estimated
len/4 and amortized. Raw data: `results/live_experiment.json`.

| Strategy (live) | Tokens/task | Accuracy |
|---|---:|---:|
| Stuffing (fair compact, all 60 facts) | 1,030.6 | 100% (75/75) |
| **Meko shared memory (k=3)** | **123.1 amortized (-88.1%)** | **80% (60/75)** |

Retrieval prompt alone: 87.7 tokens/task. Honest split: price/stock
tasks 20/20 correct every round; the 5 preference tasks failed
retrieval every round (recall 80%) and the agent abstained
("UNKNOWN") instead of fabricating — the abstention gate working,
and a query-phrasing weakness we report rather than hide.

Governance (live, 3/3 rounds each): correction via memory_update
propagated to another agent's answer ($40->$55, old price absent);
deleted expired promo no longer surfaced; contradictory writes both
surfaced so the conflict gate abstains; unknown product returned
match_quality=low and the agent abstains.

Self-learning (live): weak search shortfall -> memory_add fix ->
`selflearning_verify` outcome **improved**, band low -> high,
best_score 0.8704 ("The fix helped."). Promote verified live
(inserted_ids returned). Datapack creation, conversation, memory
add/search/update/delete, context_search all verified live.

## Results (offline simulation)

Token efficiency — 25 tasks, 60 facts, one-time write costs (885 tokens)
amortized into the per-task figure
(`results/experiment.json`, chart `results/experiment.png`):

| Strategy | Tokens/task | Accuracy |
|---|---:|---:|
| Stuffing (raw history) | 34,602.6 | 100% |
| Stuffing (fair compact baseline) | 921.6 | 100% |
| Truncation (last 8) | 3,562.6 | 8% |
| Per-agent memory | 265.8 | 24% |
| **Shared governed memory (k=3)** | **92.0 amortized (-90.0%)** | **100%** |

Retrieval alone is 56.6 tokens/task; the headline 92.0 includes the
885 one-time write tokens amortized over 25 tasks (break-even vs the
fair baseline after ~1 task; every further task widens the gap).
Cheaper alternatives collapse on quality; shared memory is the only
strategy both cheap and correct. Scaling 25 -> 400 history facts:
stuffing 21,770 -> 159,367 tokens/task, shared memory 71 -> 296
amortized over the same fixed 25 tasks (retrieval stays ~57; the
growth is write amortization, which shrinks as tasks accumulate).
k ablation: k=1 already 100% at 58.8 amortized tokens/task.

Governance — identical event streams, governed vs naive append-only /
per-agent (`results/governance.json`, chart `results/governance.png`):

| Suite | Governed shared | Naive / per-agent |
|---|---|---|
| Price accuracy after 10/20 prices change | 100% | 50% |
| Expired promo still quoted | 0% | 100% |
| Correction reaches other agents | 100% | 0% |
| Conflict detected & quarantined | 100% | 0% |
| Answered while conflict unresolved | 0% | 100% |
| Unknown question fabricated | 0% | 100% |
| Known-question accuracy | 100% | 100% |
| Near-miss ("Deluxe Edition") abstention | 90% | 0% |

**Honest boundary:** offline runs isolate context-strategy and
memory-policy effects with a simulated agent (answers correctly iff
the fact is in its retrieved slice / passes the abstention gate).
The live run replays the same tasks, suites, and metrics against
real Meko retrieval + a real LLM with exact-match grading; live numbers above.

## Architecture

```
Researcher ─┐
Shopper ────┼─► Meko datapack ── memory · knowledge · conversations
Support ────┘        ▲            artifacts · traces · learnings
                     │ context_search (slice + match_quality)
                     │ memory_add / correct / promote (governed writes)
              abstention gate: weak match / quarantined conflict /
              expired fact  ->  say what's missing, don't fabricate
```

## Meko feature mapping

| Meko feature | How we use it | Status |
|---|---|---|
| Datapack + sharing roles | One crew datapack; viewer/contributor/maintainer demo | Live verified 2026-12-25 |
| Conversations | Each agent's turns stored verbatim, thread replay | Live verified 2026-12-25 |
| Memory add/search | Facts, preferences, decisions; cited by id | Live verified 2026-12-25 |
| Memory update/delete | Correction supersedes; stale facts removed | Live verified (update/delete) |
| Learnings / promote | Private -> collective proof (invisible before, visible after) | Live verified 2026-12-25 |
| Knowledge | Catalog documents + knowledgebase search | Live verified 2026-12-25 |
| Artifacts | Benchmark report/charts stored whole | Live verified 2026-12-25 |
| Decision traces | Per-turn trace + token usage accounting | Live verified 2026-12-25 |
| context_search | One search across memory/knowledge/conversations; match_quality drives abstention | Live verified 2026-12-25 |
| Self-learning | Shortfalls -> add context -> verify improved | Live verified 2026-12-25; reported honestly even if no_change |

Offline, `LocalMeko` models the governed semantics (version chains,
conflict quarantine, TTL expiry, IDF match quality, abstention) with
the same interface, so every benchmark runs without a key.

## Setup

Requires Python 3.10+. The only runtime dependency is matplotlib
(charts); the live Meko client uses only the standard library.

```bash
git clone https://github.com/shanye-6/never-pay-twice
cd never-pay-twice
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

No API key is needed for the offline benchmarks below — they run
against `LocalMeko`, an in-memory governed store with the same
interface as the live client.

## Reproduce

```bash
python3 -m src.experiment     # token-efficiency benchmark + chart
                              # -> results/experiment.json + .png
python3 -m src.governance     # forgetting/correction/quarantine/abstention
                              # -> results/governance.json + .png
python3 -m src.benchmark      # quick stuffing vs shared-memory check
                              # -> results/benchmark.json
python3 -m pytest tests/ -q   # 11 tests
```

Expected headline (offline simulation): shared governed memory
**92.0 amortized tokens/task at 100% accuracy** vs 921.6 for the fair
compact stuffing baseline (**-90.0%**, write costs included), and
100% / 0% governed-vs-naive splits on the governance suites above.

Live mode (real Meko Cloud MCP) additionally needs a Meko API key,
passed via environment variable only — never commit it:

```bash
export MEKO_API_KEY=...       # from Meko Settings > API Keys
python3 -m src.benchmark --live
python3 src/live_smoke.py     # datapack -> search -> add -> promote -> verify
```

## Files

- `src/experiment.py` — five-strategy token benchmark (CI, ablation, scaling)
- `src/governance.py` — forgetting / correction / quarantine / abstention suites
- `src/meko_client.py` — governed offline store + live MCP client
- `src/agents.py`, `src/benchmark.py` — crew scenario, quick benchmark
- `presentation.pdf` / `presentation.pptx` — pitch deck
- `SUBMISSION.md` — submission draft (live slots marked, local only)
- `DEMO_SCRIPT.md` — <5-minute demo, second-by-second
- `PLAN.md`, `PLAN-WIN.md` — rules, scoring map, milestones

## Prior work

Sentry Agent Tracing entry: gift-shopping agent, 14,208 -> 1,430
tokens/run (-89.9%) at equal accuracy, with published traces
([write-up](https://dev.to/shanye/my-gift-shopping-agent-burned-15x-the-tokens-it-needed-sentry-traces-showed-me-why-5b60),
[repo](https://github.com/shanye-6/gift-guide-agent)). This entry is
the multi-agent, shared-memory sequel.

## License

MIT — see [LICENSE](LICENSE).
