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

## After registration (`prereg-v1`)

| Date | Change | Reason | Affects |
| --- | --- | --- | --- |
