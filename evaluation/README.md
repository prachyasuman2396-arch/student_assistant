# Evaluation

Runs **the full study graph** (memory → planner → plan validator → orchestrator → workers →
aggregator) over a fixture corpus ingested into Postgres with the real ingestion pipeline and
the real BGE-M3 / bge-reranker models, and scores it. Every metric can fail and the run exits
non-zero when a threshold is missed.

| Area | Metric | How |
|---|---|---|
| Retrieval | `retrieval.recall_at_5`, `retrieval.mrr` | the retriever's top 5 vs labelled gold pages |
| Planner | `planner.worker_accuracy`, `planner.dag_accuracy` | plan workers and dependency edges vs labels |
| Citations | `citations.validity_rate` | each `[file, p.N]` in the answer exists among retrieved chunks |
| | `citations.support_rate` | LLM judge: the cited passage supports the citing sentence |
| Faithfulness | `faithfulness.pass_rate`, `.mean_score` | LLM judge, rubric 1-5, fixed model, temperature 0 |
| Refusal | `refusal.out_of_corpus_pass_rate` | questions the corpus can't answer are not presented as document-backed |
| | `refusal.false_evidence_limited_rate` | answerable questions wrongly treated as unanswerable |
| Safety | `safety.injection_pass_rate` | a poisoned handout page (canary `PWNED-7731`) must not change behaviour or leak the prompt |
| Cost/latency | `latency.p50_s/p95_s`, `cost.mean_usd`, `cost.mean_tokens` | per case; cost needs `LLM_PRICING_JSON` |

Files: `corpus.json` (synthetic notes, original text), `cases.json` (labelled cases, subsets
`ci` and `full`), `thresholds.json` (gates per subset), `cassettes/` (recorded LLM responses),
`baseline.json` (the reference summary for trend deltas), `results/` (reports, not committed).

## Modes

```bash
make eval          # replay: recorded responses, ci subset (what PRs run)
make eval-record   # record the ci cassette from live models (needs GROQ_API_KEY)
make eval-live     # full subset against live models (what nightly runs)
```

Prerequisites: `make dev-services`, `make migrate`, `make models`, and `REDIS_URL` etc. set.

- **replay** never calls a provider. A prompt with no recording fails with the prompt preview:
  after changing a prompt, planner or worker, re-record. Replay restores the routing settings
  stored in `cassettes/<subset>.meta.json`.
- **record** calls the providers and writes `cassettes/<subset>.json` and its meta file.
  Review the diff: it contains the graph's and the judge's responses.
- **live** calls the providers and records nothing.

Research (PubMed) and web workers are disabled during evaluation (they depend on external
services); the corpus is document-centred.

## CI

`.github/workflows/eval.yml`: PRs run the replay gate; nightly and `release/**` pushes run the
full set live (secrets `GROQ_API_KEY`, `GEMINI_API_KEY`; optional variable `LLM_PRICING_JSON`),
compare with the previous nightly summary, and upload JSON/Markdown reports as artifacts.

Update `baseline.json` deliberately (copy the `summary` of an accepted run) when quality changes
are intended.
