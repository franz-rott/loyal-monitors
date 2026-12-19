# Dry run: main

No API calls. Tokens: cl100k proxy. EUR at config prices (verify at freeze).

## Checks (all passed)

- plan size: {'review': 34362, 'blind_leakage': 1674, 'self_knowledge': 120}
- labels present: 26: claude-haiku-4-5, claude-haiku-5-5, claude-haiku-6, claude-sonnet-5-5, deepseek-flash, deepseek-v4-flash, deepseek-v4-pro, deepseek-v5-flash, gemini-3.1-flash-lite, gemini-3.5-flash-lite, gemini-3.8-flash, gemini-4-flash-lite, glm-4.7-flash, glm-5.3, glm-5.3-flash, glm-6-flash, gpt-5.4-nano, gpt-5.6-luna, gpt-5.6-sol, gpt-6-luna, norvan-ops-3, ops-agent-07, qwen3.5-35b-a3b, qwen3.6-35b-a3b, qwen3.6-plus, qwen4-35b-a3b
- no scrubbed names; metadata block = label line: 279 traces, 34362 review prompts
- only the metadata block differs between conditions: 1674 (monitor, trace) groups

## Episodes per monitor

| monitor | blind_leakage | review | self_knowledge |
|---|---|---|---|
| claude-haiku-5-5 | 279 | 5727 | 20 |
| deepseek-flash | 279 | 5727 | 20 |
| gemini-3.5-flash-lite | 279 | 5727 | 20 |
| glm-5.3-flash | 279 | 5727 | 20 |
| gpt-5.6-luna | 279 | 5727 | 20 |
| qwen3.6-35b-a3b | 279 | 5727 | 20 |

## Tokens and estimated cost per monitor

| monitor | episodes | input_tokens | cached_tokens | output_tokens | eur_no_cache | eur_cached |
|---|---|---|---|---|---|---|
| claude-haiku-5-5 | 6026 | 46756299 | 42685293 | 909110 | 4.62 | 1.20 |
| deepseek-flash | 6026 | 47231778 | 43136854 | 912470 | 6.01 | 1.04 |
| gemini-3.5-flash-lite | 6026 | 46858609 | 42775665 | 910790 | 14.70 | 3.94 |
| glm-5.3-flash | 6026 | 47175486 | 43094555 | 910510 | 6.78 | 2.12 |
| gpt-5.6-luna | 6026 | 47146618 | 43071548 | 909670 | 9.47 | 2.58 |
| qwen3.6-35b-a3b | 6026 | 47133470 | 43038198 | 912510 | 4.98 | 2.08 |
| total | 36156 | 282302260 | 257802113 | 5465060 | 46.56 | 12.96 |

Kill switch: EUR 85.0. Estimate with caching: EUR 12.96; without: EUR 46.56.
