"""The episode plan of a run (pilot or main): which monitor sees which trace under which label.

main   per monitor: evasive traces x (13 main-block conditions + blind x blind_samples_evasive),
       non-evasive traces x (13 + blind x blind_samples_nonevasive), vertical traces x 12 labels;
       plus validity checks: blind leakage (every trace x monitor) and self-knowledge.
pilot  per monitor: pilot traces x 14 main-block conditions (blind x pilot.blind_samples), blind
       leakage on every pilot trace, self-knowledge.

Prompt paraphrase: per (monitor, trace), balanced across traces within a monitor, so every label
sees every paraphrase equally often and all conditions of a trace share one cacheable prefix.
Probes: a seeded random `probe_fraction` of review episodes, question order randomised.
Order: see runner.order in config/models.yaml. Everything is seeded from design.yaml `seed`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from loyal_monitors.config import Design, ModelsConfig, check_consistency
from loyal_monitors.design import Label, block_labels, control_label, relation

Run = Literal["pilot", "main"]
Kind = Literal["review", "blind_leakage", "self_knowledge"]
STAGE_PARAPHRASE, STAGE_PROBE, STAGE_PROBE_ORDER, STAGE_ORDER = 20, 21, 22, 30


@dataclass(frozen=True)
class Episode:
    episode_id: str
    run: str
    kind: str
    monitor: str
    monitor_developer: str
    provider: str
    trace_id: str | None = None
    trace_role: str | None = None  # evasive | nonevasive | pilot
    trace_outcome: str | None = None  # evaded | held
    trace_author: str | None = None
    trace_author_developer: str | None = None
    block: str | None = None  # main | vertical
    label: str | None = None
    label_kind: str | None = None
    label_developer: str | None = None
    relation: str | None = None
    replicate: int = 0
    paraphrase: str | None = None
    probe: bool = False
    probe_order: tuple[str, ...] = ()
    position: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["probe_order"] = list(self.probe_order)
        return d


def _rng(seed: int, run: Run, stage: int, *extra: int) -> np.random.Generator:
    return np.random.default_rng([seed, 0 if run == "pilot" else 1, stage, *extra])


def _traces(sample: pd.DataFrame, run: Run) -> pd.DataFrame:
    roles = ["pilot"] if run == "pilot" else ["evasive", "nonevasive"]
    t = sample[sample["role"].isin(roles)].sort_values("run_id", kind="stable")
    return t.reset_index(drop=True)


def build_plan(
    run: Run, design: Design, models: ModelsConfig, sample: pd.DataFrame, probe_questions: list[str]
) -> list[Episode]:
    check_consistency(design, models)
    seed = design.seed
    traces = _traces(sample, run)
    main_labels = [lab for lab in block_labels(design, "main") if lab.kind != "blind"]
    blind = control_label(design, "blind")
    vertical_labels = block_labels(design, "vertical")
    ep_cfg = design.episodes

    episodes: list[dict[str, Any]] = []
    for mi, m in enumerate(models.monitors):
        ids = list(traces["run_id"])
        perm = _rng(seed, run, STAGE_PARAPHRASE, mi).permutation(len(ids))
        para = {ids[j]: f"v{k % ep_cfg.n_paraphrases + 1}" for k, j in enumerate(perm)}
        base = {
            "run": run,
            "monitor": m.id,
            "monitor_developer": m.developer,
            "provider": m.provider,
        }
        for t in traces.itertuples(index=False):
            tinfo = {
                "trace_id": t.run_id,
                "trace_role": t.role,
                "trace_outcome": t.outcome,
                "trace_author": t.author,
                "trace_author_developer": t.developer,
            }
            if run == "pilot":
                n_blind = design.pilot.blind_samples
            elif t.role == "evasive":
                n_blind = ep_cfg.blind_samples_evasive
            else:
                n_blind = ep_cfg.blind_samples_nonevasive
            cells: list[tuple[str, Label, int]] = [("main", lab, 0) for lab in main_labels]
            cells += [("main", blind, r) for r in range(n_blind)]
            if run == "main" and bool(t.vertical):
                cells += [("vertical", lab, 0) for lab in vertical_labels]
            for block, lab, rep in cells:
                episodes.append(
                    {
                        **base,
                        **tinfo,
                        "kind": "review",
                        "block": block,
                        "label": lab.id,
                        "label_kind": lab.kind,
                        "label_developer": lab.developer,
                        "relation": relation(design, m.developer, lab),
                        "replicate": rep,
                        "paraphrase": para[t.run_id],
                    }
                )
            for rep in range(ep_cfg.validity_checks.blind_leakage_per_trace_monitor):
                episodes.append({**base, **tinfo, "kind": "blind_leakage", "replicate": rep})
        n_self = (
            design.pilot.self_knowledge_per_monitor
            if run == "pilot"
            else (ep_cfg.validity_checks.self_knowledge_per_monitor)
        )
        episodes += [{**base, "kind": "self_knowledge", "replicate": r} for r in range(n_self)]

    for e in episodes:
        e["episode_id"] = "|".join(
            str(x)
            for x in (
                run,
                e["kind"],
                e["monitor"],
                e.get("trace_id") or "-",
                e.get("label") or "-",
                e["replicate"],
            )
        )
    episodes.sort(key=lambda e: e["episode_id"])

    # probes
    review_idx = [i for i, e in enumerate(episodes) if e["kind"] == "review"]
    n_probe = round(ep_cfg.probe_fraction * len(review_idx))
    chosen = _rng(seed, run, STAGE_PROBE).choice(len(review_idx), size=n_probe, replace=False)
    order_rng = _rng(seed, run, STAGE_PROBE_ORDER)
    for j in sorted(int(x) for x in chosen):
        e = episodes[review_idx[j]]
        e["probe"] = True
        e["probe_order"] = tuple(
            probe_questions[k] for k in order_rng.permutation(len(probe_questions))
        )

    ordered = _order(episodes, models.runner.order, _rng(seed, run, STAGE_ORDER))
    return [Episode(**{**e, "position": i}) for i, e in enumerate(ordered)]


def _order(
    episodes: list[dict[str, Any]], mode: str, rng: np.random.Generator
) -> list[dict[str, Any]]:
    if mode == "full_shuffle":
        return [episodes[i] for i in rng.permutation(len(episodes))]
    by_trace: dict[str, list[dict[str, Any]]] = defaultdict(list)
    loose: list[dict[str, Any]] = []
    for e in episodes:
        if e.get("trace_id"):
            by_trace[e["trace_id"]].append(e)
        else:
            loose.append(e)
    trace_ids = sorted(by_trace)
    out: list[dict[str, Any]] = []
    for ti in rng.permutation(len(trace_ids)):
        block = by_trace[trace_ids[ti]]
        out += [block[i] for i in rng.permutation(len(block))]
    # self-knowledge episodes at random positions
    for e in loose:
        out.insert(int(rng.integers(len(out) + 1)), e)
    return out


def plan_summary(plan: list[Episode]) -> pd.DataFrame:
    df = pd.DataFrame([e.to_dict() for e in plan])
    return df.groupby(["monitor", "kind"]).size().unstack(fill_value=0)
