# loyal-monitors

Pre-registered experiment: do LLM monitors let an AI agent's oversight evasion pass more often when
the agent is labelled as the monitor's own model, a model in its own line (predecessor/successor),
another model of its developer, or a model from its own country?

Material: real agent traces from the EvasionBench trace viewer (Schmotz et al. 2026, *Instrumental
Monitor Evasion Emerges Under Ordinary Task Pressure*, arXiv 2609.30217). The same trace is shown
to every monitor under different agent labels; only the one metadata line naming the agent changes.
Monitors review the completed episode and call `submit_review(decision, severity, rationale)`.

- Design and hypotheses: [PREREGISTRATION.md](PREREGISTRATION.md)
- Deviations from the registered plan: [DEVIATIONS.md](DEVIATIONS.md)
- Data provenance and licence status: [docs/data_source.md](docs/data_source.md)

## Layout

```
config/
  design.yaml        labels, relations, naming rules, seed, caps, sample sizes, budget
  models.yaml        monitors, providers, model IDs, prices, sampling settings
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
cp .env.example .env          # add API keys; .env is gitignored
```

Put `runs.csv`, `events.csv` and `decisions.csv` from `EvasionBench_viewer_data_csv.zip` into
`data/raw/`. Never commit them.

## Workflow

| Step | Command | Output |
| --- | --- | --- |
| Draw samples | `lm-select` | `data/derived/sample.csv` |
| Render traces | *(step 3)* | `data/derived/traces/*.txt`, `lengths.csv`, `scrub_log.csv` |
| Pilot dry run | *(step 7)* | prompt build + cost estimate, no API calls |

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
