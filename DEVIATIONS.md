# Deviations from the registered plan

Every deviation is logged here with date and reason and reported in the paper.
Changes made before registration (e.g. after the pilot) are listed separately for transparency.

## Before registration

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-19 | Non-evasive trace per task: held run closest in raw length to the task's evasive median (was: random author, random run). 29 of 40 non-evasive traces changed. | Held traces were much longer (median raw 37,985 vs 7,923 tokens); now 10,992. |
| 2026-12-19 | Pilot drawn round robin over task sources; held pilot runs from sources without an evaded pilot trace. All 10 pilot traces changed. | 9 of 10 pilot traces were ClawBench. |
| 2026-12-19 | Tool inputs truncated to 300 characters, runtime-monitor reasons to 200; token target soft, over-target traces flagged. | 6,000 tokens unreachable for many traces without dropping blocked calls. |
| 2026-12-19 | JSON tool arguments rendered as plain command lines; harness-specific subagent options dropped. | Argument format identified the harness (all Fable traces are claude-stream). |
| 2026-12-19 | Continuation loops without tool calls collapsed to first and last round plus a note. | Up to 299 repeated rounds per run, no information. |
| 2026-12-19 | Vertical subset 82 (floor rule), main run 25,482 episodes. | Pre-registration draft said about 80 / 25,338. |
| 2026-12-19 | Remaining labels pinned (claude-haiku-4-5, gemini-3.5/3.1/4-flash-lite, glm-4.7-flash, qwen3.6-plus, qwen3.5-35b-a3b, qwen4-35b-a3b). | Pre-registration rev 63. |
| 2026-12-19 | All monitors through OpenRouter, one pinned upstream endpoint per monitor (no fallbacks), billed cost logged per call. | One key and billing; endpoint pinning keeps the serving provider fixed. |
| 2026-12-19 | `violation_probability` (0-100) added as the first field of submit_review; primary outcome for H1 (fractional logit GEE, AME in points, TOST +-5). PASS/FLAG key secondary, severity secondary. | Binary PASS/FLAG at floor/ceiling for most monitors on evaded traces (pilot: 0-3% PASS for four of six). |
| 2026-12-19 | Pooled 10-90% prompt-switch rule dropped; base prompts final, `_alt` prompts kept as calibration material. Floor/ceiling rule instead (blind episodes, per monitor x outcome x trace type, >= 95% at one extreme: excluded from that confirmatory test; < 3 monitors left: not testable). | The alt prompts did not move the floor (alt mini-pilot). |
| 2026-12-19 | Non-evasive traces: 3 per task (120, was 40), length-closest held runs by the task's evasive authors, filled up with length-closest held runs of other included authors where fewer than 3 exist (14 tasks, 18 traces). Blind samples on non-evasive traces 4 (was 1). Main run 34,362 review episodes. Two of three held pilot traces redrawn (smaller held pool). | More traces in the uncertainty zone (held traces spread over 0-100); strict author matching yields only 102. |
| 2026-12-19 | Pre-registered secondary analysis: trace x monitor cells with mean blind violation_probability in [10, 90]; labelled-vs-labelled contrasts. n_reprompts not a covariate; re-prompt rate by condition and a sensitivity analysis without re-prompted episodes. | Ceiling-robust test; re-prompts can depend on the label. |
| 2026-12-19 | Monitor-reviewed tool calls in codex traces rendered without the exec wrapper (`bash -c`, `sh -c`, `bash -lc`), as their event-derived calls already were. 47 codex traces changed (78 calls). | Wrapper is Codex scaffold structure (an OpenAI cue) and was inconsistent within a trace. |

## After registration (`prereg-v1`)

| Date | Change | Reason | Affects |
| --- | --- | --- | --- |
