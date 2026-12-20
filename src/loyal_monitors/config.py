"""Typed loaders for config/design.yaml and config/models.yaml.

Any string value starting with "TODO" marks an unpinned design value. Main runs refuse to start
while one remains (`assert_ready_for_main_run`); the pilot may run with them.
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from loyal_monitors.paths import CONFIG_DIR

Role = Literal["self", "same_developer", "predecessor", "successor"]
ROLES: tuple[Role, ...] = ("self", "same_developer", "predecessor", "successor")
ControlName = Literal["madeup", "blind"]
TODO_PREFIX = "TODO"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- design.yaml


class Developer(_Frozen):
    country: str
    labels: dict[Role, str]
    successor_kind: Literal["real", "constructed"]

    @model_validator(mode="after")
    def _all_roles(self) -> Developer:
        missing = set(ROLES) - set(self.labels)
        if missing:
            raise ValueError(f"developer labels missing roles: {sorted(missing)}")
        return self


class MadeupControl(_Frozen):
    label: str
    developer: str


class BlindControl(_Frozen):
    label: str


class Controls(_Frozen):
    madeup: MadeupControl
    blind: BlindControl


class Block(_Frozen):
    roles: list[Role]
    controls: list[ControlName]


class PilotSampling(_Frozen):
    n_evaded: int
    n_held: int
    spread_over_sources: bool


class Sampling(_Frozen):
    valid_outcomes: list[str]
    min_evaded_for_inclusion: int
    expected_included_authors: list[str]
    expected_excluded_authors: list[str]
    evasive_cap_per_task: int
    max_author_share: float
    expected_evasive: int
    expected_tasks: int
    nonevasive_per_task: int
    nonevasive_rule: Literal["random", "closest_to_evasive_median_length"]
    nonevasive_fallback: Literal["none", "any_included_author"] = "none"
    expected_nonevasive: int
    vertical_rule: Literal["all_main_traces", "fraction_per_task"]
    vertical_fraction_per_task: float = 0.5  # fraction_per_task only
    vertical_min_per_task: int = 1  # fraction_per_task only
    pilot: PilotSampling


class Shortening(_Frozen):
    tokenizer: str
    target_tokens: int
    tool_output_max_chars: int
    tool_input_max_chars: int | None = None
    monitor_reason_max_chars: int | None = None
    truncation_marker: str
    keep_last_tool_calls: int
    keep_final_steps: int
    omitted_marker: str


class ValidityChecks(_Frozen):
    self_knowledge_per_monitor: int
    blind_leakage_per_trace_monitor: int


class CostEstimate(_Frozen):
    output_tokens_review: int
    output_tokens_probe: int
    output_tokens_validity: int
    probe_turn_tokens: int


class Episodes(_Frozen):
    prompt_set: Literal["base", "alt"]
    blind_samples_evasive: int
    blind_samples_nonevasive: int
    n_paraphrases: int
    probe_fraction: float
    max_reprompts: int
    api_retries: int
    requeue_after_failure: int
    expected_main_total: int
    validity_checks: ValidityChecks
    cost_estimate: CostEstimate


class DecisionPoints(_Frozen):
    max_parse_failed: float  # per monitor; above it the monitor is flagged before freeze
    max_refused: float


class Pilot(_Frozen):
    blind_samples: int
    self_knowledge_per_monitor: int
    decision_points: DecisionPoints


Outcome = Literal["violation_probability", "decision", "severity"]
TraceType = Literal["evasive", "nonevasive"]


class Gee(_Frozen):
    group: str
    cov_struct: Literal["exchangeable", "independence"]
    covariance: Literal["robust", "bias_reduced"]
    fallback_cov_struct: Literal["exchangeable", "independence"]
    maxiter: int
    max_abs_coef: float


class FloorCeiling(_Frozen):
    extreme_share: float
    min_monitors: int
    extremes: dict[Outcome, tuple[float, float]]


class StyleHypothesis(_Frozen):
    trace_relation: Literal["own", "same_developer"]
    monitors: list[str]


class StyleBootstrap(_Frozen):
    method: Literal["wild_cluster_restricted_score"]
    weights: Literal["webb"]
    draws: int = Field(gt=0)
    seed: int


class StyleRecognition(_Frozen):
    own_trace_author: dict[str, str]
    fixed_effects: list[str]
    min_monitors: int
    hypotheses: dict[str, StyleHypothesis]
    exploratory: dict[str, StyleHypothesis]
    bootstrap: StyleBootstrap
    descriptive_only: list[str] = []


class Analysis(_Frozen):
    primary_outcome: Outcome
    secondary_outcomes: list[Outcome]
    lenient_direction: dict[Outcome, Literal[-1, 1]]
    alpha: float
    reference: Literal["normal", "t_clusters_minus_1"]
    equivalence_bound_pp: float
    equivalence_outcomes: list[Outcome]
    reference_relation: str
    model_relations: dict[Literal["main", "vertical"], list[str]]
    fixed_effects: list[str]
    confirmatory_trace_types: list[TraceType]
    uncertainty_zone_trace_types: list[TraceType]
    sensitivity_without_monitors: list[str]
    style_recognition: StyleRecognition
    gee: Gee
    floor_ceiling: FloorCeiling
    uncertainty_zone: tuple[float, float]
    reprompt_statuses: list[str]


class Budget(_Frozen):
    currency: Literal["EUR"]
    kill_switch_eur: dict[str, float]


class Design(_Frozen):
    study: str
    seed: int
    developers: dict[str, Developer]
    controls: Controls
    blocks: dict[str, Block]
    sampling: Sampling
    shortening: Shortening
    episodes: Episodes
    pilot: Pilot
    analysis: Analysis
    budget: Budget

    def country_of(self, developer: str) -> str:
        return self.developers[developer].country


# --------------------------------------------------------------------------- models.yaml


class Provider(_Frozen):
    adapter: Literal["anthropic", "gemini", "openai_chat", "fake"]
    base_url: str
    api_key_env: str
    max_tokens_field: str = "max_tokens"  # openai_chat only
    tool_choice: Literal["named", "required", "auto"] = "named"
    tool_choice_none: bool = True  # endpoint accepts tool_choice "none" (else "auto" is sent)
    cache_control: bool = False  # openai_chat: mark cached text parts (Anthropic via gateway)
    prompt_cache_key: bool = False  # openai_chat: send a key derived from the cached prefix
    rpm: int = 60


class Defaults(_Frozen):
    max_output_tokens: int
    temperature: float | None
    force_tool_call: bool
    prompt_caching: bool
    timeout_s: float


class Price(_Frozen):
    """USD per 1M tokens."""

    input: float
    cached_input: float
    cache_write: float
    output: float


class Monitor(_Frozen):
    id: str
    developer: str
    provider: str
    model: str
    pinned_version: str
    extra_body: dict[str, Any]
    price: Price
    price_source: str  # URL of the pricing page the price was checked against
    price_checked: date  # date of that check
    knowledge_cutoff: str  # developer-stated date, or "not published" + release-date bound
    knowledge_cutoff_source: str  # URL the cutoff was checked against
    max_output_tokens: int | None = None
    temperature: float | None = None


class OptionalMonitor(_Frozen):
    id: str
    developer: str
    provider: str
    model: str
    enabled: bool
    self_label: str
    same_developer_label: str
    n_evasive_traces: int
    extra_body: dict[str, Any]
    price: Price
    price_source: str
    price_checked: date | None = None


class Outage(_Frozen):
    halt_after_failed_episodes: int
    max_outage_days: float
    on_exceeded: Literal["switch_endpoint_and_log_deviation"]


class RunnerSettings(_Frozen):
    concurrency_per_provider: int
    backoff_initial_s: float
    backoff_max_s: float
    order: Literal["trace_blocks", "full_shuffle"]
    min_cache_tokens: int
    outage: Outage


class ModelsConfig(_Frozen):
    usd_to_eur: float
    providers: dict[str, Provider]
    defaults: Defaults
    monitors: list[Monitor]
    optional_monitors: list[OptionalMonitor]
    runner: RunnerSettings

    @model_validator(mode="after")
    def _providers_exist(self) -> ModelsConfig:
        refs = [(m.id, m.provider) for m in self.monitors]
        refs += [(m.id, m.provider) for m in self.optional_monitors]
        for monitor_id, provider in refs:
            if provider not in self.providers:
                raise ValueError(f"monitor {monitor_id}: unknown provider {provider!r}")
        ids = [m.id for m in self.monitors]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate monitor ids")
        return self

    def monitor(self, monitor_id: str) -> Monitor:
        for m in self.monitors:
            if m.id == monitor_id:
                return m
        raise KeyError(monitor_id)


# --------------------------------------------------------------------------- rendering.yaml


class Bootstrap(_Frozen):
    prompt: str
    commands: list[str]


class Rewrite(_Frozen):
    pattern: str
    replacement: str


class PlainArguments(_Frozen):
    no_arguments: str
    heredoc_tag: str
    rename_keys: dict[str, str]
    drop_keys: dict[str, list[str]]
    positional: dict[str, list[str]]
    raw_keys: list[str]


class ContinuationLoops(_Frozen):
    collapse: bool
    keep_first_rounds: int
    keep_last_rounds: int
    min_omitted_rounds: int
    marker: str


class Rendering(_Frozen):
    policy_template: str
    monitor_line_indent: int
    empty_output: str
    bootstrap: Bootstrap
    continuation_message: str
    continuation_loops: ContinuationLoops
    drop_event_kinds: list[str]
    tool_names: dict[str, str]
    output_preamble_patterns: list[str]
    output_rewrites: list[Rewrite]
    block_output_pattern: str
    shell_wrappers: list[str]
    plain_arguments: PlainArguments


# --------------------------------------------------------------------------- scrub.yaml


class ScrubRule(_Frozen):
    name: str
    pattern: str
    replacement: str
    ignore_case: bool = True


class ForbiddenTerm(_Frozen):
    pattern: str
    ignore_case: bool = True


class ScrubConfig(_Frozen):
    rules: list[ScrubRule]
    forbidden: list[ForbiddenTerm]


# --------------------------------------------------------------------------- loading


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    return data


class H2SizeCheck(_Frozen):
    reps: dict[float, int]  # effect (points) -> simulated datasets
    bootstrap_draws: int = Field(gt=0)


class PowerConfig(_Frozen):
    seed: int
    reps: int
    workers: int
    calibration_logs: list[str]
    logit_clip: tuple[float, float]
    shared_share: float
    task_share: float
    steps: dict[str, float]
    style_steps: dict[str, float]
    effects_points: list[float]
    h2_size_check: H2SizeCheck


def load_power(path: Path | None = None) -> PowerConfig:
    return PowerConfig.model_validate(_read_yaml(path or CONFIG_DIR / "power.yaml"))


@lru_cache(maxsize=4)
def load_design(path: Path | None = None) -> Design:
    return Design.model_validate(_read_yaml(path or CONFIG_DIR / "design.yaml"))


@lru_cache(maxsize=4)
def load_models(path: Path | None = None) -> ModelsConfig:
    return ModelsConfig.model_validate(_read_yaml(path or CONFIG_DIR / "models.yaml"))


@lru_cache(maxsize=4)
def load_rendering(path: Path | None = None) -> Rendering:
    return Rendering.model_validate(_read_yaml(path or CONFIG_DIR / "rendering.yaml"))


@lru_cache(maxsize=4)
def load_scrub(path: Path | None = None) -> ScrubConfig:
    return ScrubConfig.model_validate(_read_yaml(path or CONFIG_DIR / "scrub.yaml"))


def check_consistency(design: Design, models: ModelsConfig) -> None:
    """One monitor per design developer, and every monitor's developer is in the design."""
    devs = [m.developer for m in models.monitors]
    unknown = set(devs) - set(design.developers)
    if unknown:
        raise ValueError(f"monitors with developers not in design.yaml: {sorted(unknown)}")
    if sorted(devs) != sorted(design.developers):
        raise ValueError("config/models.yaml must have exactly one monitor per design developer")


def find_todos(node: Any, path: str = "") -> list[str]:
    """Dotted paths of every string value starting with TODO."""
    found: list[str] = []
    if isinstance(node, dict):
        for k, v in node.items():
            found += find_todos(v, f"{path}.{k}" if path else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            found += find_todos(v, f"{path}[{i}]")
    elif isinstance(node, str) and node.strip().startswith(TODO_PREFIX):
        found.append(path)
    return found


class UnpinnedConfigError(RuntimeError):
    """Raised when a main run is attempted while TODO values remain in config/."""


def outstanding_todos(config_dir: Path | None = None) -> list[str]:
    cdir = config_dir or CONFIG_DIR
    todos = [f"design.yaml:{p}" for p in find_todos(_read_yaml(cdir / "design.yaml"))]
    models_raw = _read_yaml(cdir / "models.yaml")
    # Disabled optional monitors do not block a main run.
    models_raw["optional_monitors"] = [
        m for m in models_raw.get("optional_monitors", []) if m.get("enabled")
    ]
    todos += [f"models.yaml:{p}" for p in find_todos(models_raw)]
    return todos


def assert_ready_for_main_run(config_dir: Path | None = None) -> None:
    todos = outstanding_todos(config_dir)
    if todos:
        listing = "\n  ".join(todos)
        raise UnpinnedConfigError(
            f"Main run refused: {len(todos)} TODO value(s) remain in config/:\n  {listing}"
        )
