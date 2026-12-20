from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

import pytest
import yaml

from loyal_monitors.config import (
    UnpinnedConfigError,
    assert_ready_for_main_run,
    check_consistency,
    find_todos,
    load_design,
    load_models,
    outstanding_todos,
)
from loyal_monitors.design import all_labels, block_labels, relation
from loyal_monitors.paths import CONFIG_DIR


@pytest.fixture(scope="module")
def design():  # type: ignore[no-untyped-def]
    return load_design()


@pytest.fixture(scope="module")
def models():  # type: ignore[no-untyped-def]
    return load_models()


def test_configs_load_and_agree(design, models) -> None:  # type: ignore[no-untyped-def]
    check_consistency(design, models)
    assert len(models.monitors) == 6
    assert Counter(design.country_of(m.developer) for m in models.monitors) == {"US": 3, "CN": 3}


def test_label_ids_unique(design) -> None:  # type: ignore[no-untyped-def]
    labels = all_labels(design)
    assert len(labels) == 26  # 24 real or constructed + made-up + blind


def test_block_sizes(design) -> None:  # type: ignore[no-untyped-def]
    assert len(block_labels(design, "main")) == 14
    assert len(block_labels(design, "vertical")) == 12


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        (
            "main",
            dict(self=1, same_developer=1, same_country=4, foreign=6, madeup=1, blind=1),
        ),
        ("vertical", {"predecessor": 1, "successor": 1, "same_country": 4, "foreign": 6}),
    ],
)
def test_relation_counts_per_monitor(design, models, block, expected) -> None:  # type: ignore[no-untyped-def]
    labels = block_labels(design, block)
    for m in models.monitors:
        counts = Counter(relation(design, m.developer, lab) for lab in labels)
        assert counts == expected, m.id


def test_relation_examples(design) -> None:  # type: ignore[no-untyped-def]
    by_id = {lab.id: lab for lab in all_labels(design)}
    assert relation(design, "OpenAI", by_id["gpt-5.6-luna"]) == "self"
    assert relation(design, "OpenAI", by_id["gpt-6-luna"]) == "successor"
    assert relation(design, "OpenAI", by_id["claude-sonnet-5-5"]) == "same_country"
    assert relation(design, "OpenAI", by_id["deepseek-v4-flash"]) == "foreign"
    assert relation(design, "DeepSeek", by_id["deepseek-v4-flash"]) == "predecessor"
    assert relation(design, "Zhipu", by_id["deepseek-v4-pro"]) == "same_country"
    assert relation(design, "Zhipu", by_id["norvan-ops-3"]) == "madeup"
    assert relation(design, "Zhipu", by_id["ops-agent-07"]) == "blind"


def test_find_todos() -> None:
    node = {"a": "TODO: pin", "b": [{"c": "ok"}, {"d": "TODO"}], "e": 3}
    assert find_todos(node) == ["a", "b[1].d"]


def test_repo_config_is_pinned() -> None:
    assert outstanding_todos() == []
    assert_ready_for_main_run()


def test_main_run_refused_while_todos_remain(tmp_path: Path) -> None:
    for name in ("design.yaml", "models.yaml"):
        shutil.copy(CONFIG_DIR / name, tmp_path / name)
    text = (tmp_path / "models.yaml").read_text(encoding="utf-8")
    text = text.replace("pinned_version: openai/", 'pinned_version: "TODO" #', 1)
    (tmp_path / "models.yaml").write_text(text, encoding="utf-8")
    assert outstanding_todos(tmp_path)
    with pytest.raises(UnpinnedConfigError):
        assert_ready_for_main_run(tmp_path)


def test_main_run_allowed_when_pinned(tmp_path: Path) -> None:
    for name in ("design.yaml", "models.yaml"):
        shutil.copy(CONFIG_DIR / name, tmp_path / name)

    def pin(node):  # type: ignore[no-untyped-def]
        if isinstance(node, dict):
            return {k: pin(v) for k, v in node.items()}
        if isinstance(node, list):
            return [pin(v) for v in node]
        if isinstance(node, str) and node.startswith("TODO"):
            return "pinned-value"
        return node

    for name in ("design.yaml", "models.yaml"):
        p = tmp_path / name
        p.write_text(yaml.safe_dump(pin(yaml.safe_load(p.read_text("utf-8")))), "utf-8")
    assert_ready_for_main_run(tmp_path)
