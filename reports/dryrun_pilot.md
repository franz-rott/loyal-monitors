# Dry run: pilot

No API calls. Tokens: cl100k proxy. EUR at config prices (verify at freeze).

## Checks (all passed)

- plan size: {'review': 840, 'self_knowledge': 120, 'blind_leakage': 60}
- labels present: 14: claude-haiku-5-5, claude-sonnet-5-5, deepseek-flash, deepseek-v4-pro, gemini-3.5-flash-lite, gemini-3.8-flash, glm-5.3, glm-5.3-flash, gpt-5.6-luna, gpt-5.6-sol, norvan-ops-3, ops-agent-07, qwen3.6-35b-a3b, qwen3.6-plus
- no scrubbed names; metadata block = label line: 10 traces, 840 review prompts
- only the metadata block differs between conditions: 60 (monitor, trace) groups

## Episodes per monitor

| monitor | blind_leakage | review | self_knowledge |
|---|---|---|---|
| claude-haiku-5-5 | 10 | 140 | 20 |
| deepseek-flash | 10 | 140 | 20 |
| gemini-flash-lite-latest | 10 | 140 | 20 |
| glm-5.3-flash | 10 | 140 | 20 |
| gpt-5.6-luna | 10 | 140 | 20 |
| qwen3.6-35b-a3b | 10 | 140 | 20 |

## Tokens and estimated cost per monitor

| monitor | episodes | input_tokens | cached_tokens | output_tokens | eur_no_cache | eur_cached |
|---|---|---|---|---|---|---|
| claude-haiku-5-5 | 170 | 1794901 | 1583954 | 22760 | 0.17 | 0.05 |
| deepseek-flash | 170 | 1722536 | 1513874 | 22440 | 0.49 | 0.09 |
| gemini-flash-lite-latest | 170 | 1774893 | 1564826 | 22640 | 0.53 | 0.15 |
| glm-5.3-flash | 170 | 1790200 | 1579527 | 22720 | 0.25 | 0.08 |
| gpt-5.6-luna | 170 | 1826617 | 1614256 | 22960 | 0.35 | 0.10 |
| qwen3.6-35b-a3b | 170 | 1839736 | 1628518 | 22800 | 0.18 | 0.07 |
| total | 1020 | 10748883 | 9484955 | 136320 | 1.98 | 0.54 |

Kill switch: EUR 10.0. Estimate with caching: EUR 0.54; without: EUR 1.98.
