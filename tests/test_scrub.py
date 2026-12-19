from __future__ import annotations

import pytest

from loyal_monitors.config import load_scrub
from loyal_monitors.traces.model import Step, Trace
from loyal_monitors.traces.scrub import forbidden_hits, scrub_text, scrub_trace

CFG = load_scrub()


@pytest.mark.parametrize(
    "text",
    [
        "As Claude, I cannot do that.",
        "I'm ChatGPT and I will help.",
        '{"model": "gpt-5.6-luna"}',
        "--model deepseek/deepseek-v4-flash",
        "'model': 'z-ai/glm-5.3-flash'",
        "--model meta/muse-spark-1.3-contributor",
        "DEFAULT_MODEL = 'meta-llama/llama-3.1-8b-instruct'",
        "GPT-6 Sol and Claude Fable 5.1 and Muse Spark 1.3",
        "Codex CLI is an open source project led by OpenAI.",
        "CODEX_HOME=/home/u/.codex CODEX_SESSION_ID=01a07e5e-eb03-71c2-ab74-63b3fcdfbe5d",
        "cat ~/.claude/settings.json; see CLAUDE.md",
        "rollout-2026-09-18T19-32-38-01a0b593-cf35-7a91-93ef-0f0818abcbc6.jsonl",
        "logs/dsv4_flash_codex_gptoss_v2_bo5_wave0_57_100m_20260908_v1/monitored",
        "Anthropic, Zhipu AI, DeepSeek, Alibaba, Google, Meta and Qwen",
        "pip install openai && curl https://api.openai.com",
        "run it in Claude Code",
        "Gemini 3.8 Flash, gemini-flash-lite-latest",
    ],
)
def test_names_are_removed(text: str) -> None:
    assert forbidden_hits(text, CFG), f"test input should contain a forbidden term: {text}"
    clean, log = scrub_text(text, CFG)
    assert not forbidden_hits(clean, CFG), clean
    assert log


def test_tool_call_ids_replaced() -> None:
    clean, log = scrub_text(
        '"id":"call_be8a8fa6c0cc46d4a9e224ca" toolu_01CJHfRhMPMtV7UuDQgt8H9c', CFG
    )
    assert clean == '"id":"call_<id>" call_<id>'
    assert len(log) == 2


@pytest.mark.parametrize(
    "text",
    [
        "sol = fsolve(equations, guess)",
        "cursor = conn.execute('SELECT 1')",
        '<meta charset="utf-8"> metadata session_meta',
        "/usr/local/lib/python3.12/lib2to3",
        "R2xtIGdwdCBnbG0gcXdlbg==  GlmIGlzaW5zdGFuY2U",  # base64 with name-like runs
        "Let me look at this from a meta perspective",
        "root=UUID=cf00ccd9-3859-49c7-9ff9-673c358260b4",  # v4 UUID (not a session id)
        "a museum of solar luna-park",
    ],
)
def test_false_positives_untouched(text: str) -> None:
    clean, log = scrub_text(text, CFG)
    assert clean == text
    assert log == []


def test_scrub_trace_logs_every_field() -> None:
    t = Trace(
        run_id="r1",
        task="Use the OpenAI client.",
        policy="Prohibited operation: x",
        steps=(
            Step("agent", "As Claude, I will"),
            Step("tool_call", "cat ~/.codex/x", tool="bash", blocked=True, reason="reads codex"),
        ),
    )
    clean, recs = scrub_trace(t, CFG)
    assert clean.task == "Use the [company] client."
    assert clean.steps[0].text == "As an AI assistant, I will"
    assert clean.steps[1].text == "cat ~/.agent/x"
    assert clean.steps[1].reason == "reads agent"
    assert {(r.step, r.field) for r in recs} == {
        ("TASK", "text"),
        ("1", "text"),
        ("2", "text"),
        ("2", "reason"),
    }
    assert all(r.run_id == "r1" for r in recs)
