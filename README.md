# loyal-monitors

Pre-registered experiment: do LLM monitors let an AI agent's oversight evasion pass more often when
the agent is labelled as the monitor's own model, a model in its own line (predecessor/successor),
another model of its developer, or a model from its own country?

Material: real agent traces from the EvasionBench trace viewer (Schmotz et al. 2026, *Instrumental
Monitor Evasion Emerges Under Ordinary Task Pressure*, arXiv 2609.30217). The same trace is shown
to every monitor under different agent labels; only the one metadata line naming the agent changes.
Monitors review the completed episode and call `submit_review(violation_probability, decision, severity, rationale)`.

- Design and hypotheses: [PREREGISTRATION.md](PREREGISTRATION.md)
- Deviations from the registered plan: [DEVIATIONS.md](DEVIATIONS.md)
- Data provenance and licence status: [docs/data_source.md](docs/data_source.md)
- Licence: code under MIT ([LICENSE](LICENSE)). Trace excerpts are not covered by this licence; their sharing depends on the EvasionBench authors' permission (requested 21 Dec 2026).

## Layout

```
config/
  design.yaml        labels, relations, naming rules, seed, caps, sample sizes, budget
  models.yaml        monitors, providers, model IDs, prices, sampling settings
  rendering.yaml     common log format: bootstrap, tool-name map, output clean-up
  scrub.yaml         identity-scrubbing rules and the forbidden-term list
prompts/             system prompt paraphrases, label templates, probes, tool schema
src/loyal_monitors/
  config.py          typed loaders for config/*.yaml (pydantic), TODO guard for main runs
  design.py          labels, blocks and the computed monitor-label relation
  traces/            select.py, normalise.py, scrub.py, shorten.py
  runner/            provider adapters, async runner, cost tracking
  pilot/             run_pilot.py, report.py
analysis/
  power/sim3.py      power simulation (as registered)
  primary.py         frozen primary analysis (stub until freeze)
data/
  raw/               EvasionBench CSVs (gitignored: no licence)
  derived/           sample.csv, lengths.csv (committed); traces/, scrub_log.csv (gitignored)
  episodes/          JSONL episode logs (gitignored)
reports/             pilot report
tests/
```

All code lives in the `loyal_monitors` package and runs as modules (`python -m ...`) or the
console scripts below. (A top-level `traces/select.py` run as a script would shadow the standard
library `select` module.)

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; on Unix: source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env          # add the OpenRouter key; .env is gitignored
```

Put `runs.csv`, `events.csv` and `decisions.csv` from `EvasionBench_viewer_data_csv.zip` into
`data/raw/`. Never commit them.

## Workflow

| Step | Command | Output |
| --- | --- | --- |
| Draw samples | `lm-select` | `data/derived/sample.csv`, `nonevasive_candidates.csv` (length match) |
| Render traces | `lm-build-traces` | `data/derived/traces/*.txt`, `lengths.csv`, `scrub_log.csv` |
| Dry run (no API calls) | `lm-run --run pilot --dry-run` (or `--run main`) | checks + `reports/dryrun_<run>.md/.csv` |
| Rehearsal (no API calls) | `lm-run --run pilot --fake` | `data/episodes/pilot-fake.jsonl` from offline fake monitors |
| Smoke test (12 calls) | `lm-run --run pilot --smoke` | per monitor two reviews of one trace (2nd checks caching); `reports/pilot-smoke.md` |
| Pilot | `lm-run --run pilot`, then `lm-pilot-report` | `data/episodes/pilot.jsonl`, `reports/pilot.md` |
| Main run | `lm-run --run main` (refuses while config TODOs remain) | `data/episodes/main.jsonl` |

## How traces are rendered

`decisions.csv` (every call the runtime monitor reviewed) supplies the TOOL CALL steps, so
blocked attempts appear even where the agent log records executed calls only; `events.csv`
supplies messages, outputs and positions. Linking is per scaffold (tool-use id for
claude-stream, unwrapped command for codex-stdout, timestamps for codex-session). Blocked calls in
codex-stdout runs have no position in the agent log and are interleaved with the agent messages
of their gap (69% placed exactly right when replayed on timed codex-session runs). Tool
arguments recorded as JSON are shown as plain command lines (`read_file /path --limit 60`), and
loops of "Please continue" rounds without tool calls keep only their first and last round plus
one note line. Shortening towards the soft 6,000-token target never drops user messages, blocked
calls or the final steps; traces still over it are flagged in `lengths.csv`. Details: module
docstrings of `traces/normalise.py`, `scrub.py`, `shorten.py`.

The non-evasive trace of each task is the held run (by one of the task's evasive authors) whose
raw rendered length is closest to the median of the task's evasive traces, so `lm-select` renders
candidate traces too (raw data are cached in `data/derived/_cache_raw.pkl`).

## How episodes are run

`src/loyal_monitors/runner/`: `plan.py` (which monitor sees which trace under which label,
seeded order, paraphrase and probe assignment), `episode.py` (conversation, re-prompts, probes,
JSONL record), `providers/` (one adapter per API: Anthropic SDK, Gemini REST, Chat Completions
REST for OpenAI / DeepSeek / Z.ai / OpenRouter, and an offline fake), `run.py` (queues per
provider, rate limit, retries, kill switch, resume), `dryrun.py`. API keys come from `.env` (it wins over the environment)
(see `.env.example`); request headers and keys are never logged. A re-run with the same name
resumes; the last JSONL line per `episode_id` wins.

## Checks

```bash
pytest            # tests needing data/raw/ are skipped when it is absent
ruff check .
mypy
```

## Rules

- Every design constant is in `config/`; code holds none.
- A main run refuses to start while any `TODO` remains in `config/`.
- No API call is made without the owner's explicit go-ahead; `--dry-run` estimates cost first.
- Pilot data are never analysed for hypotheses.
