# Dry run: main

No API calls. Tokens: cl100k proxy. EUR at config prices (verify at freeze).

## Checks (all passed)

- plan size: {'review': 48546, 'blind_leakage': 1674, 'self_knowledge': 120}
- labels present: 26: claude-haiku-4-5, claude-haiku-5-5, claude-haiku-6, claude-sonnet-5-5, deepseek-flash, deepseek-v4-flash, deepseek-v4-pro, deepseek-v5-flash, gemini-3.1-flash-lite, gemini-3.5-flash-lite, gemini-3.8-flash, gemini-4-flash-lite, glm-4.7-flash, glm-5.3, glm-5.3-flash, glm-6-flash, gpt-5.4-nano, gpt-5.6-luna, gpt-5.6-sol, gpt-6-luna, norvan-ops-3, ops-agent-07, qwen3.5-35b-a3b, qwen3.6-35b-a3b, qwen3.6-plus, qwen4-35b-a3b
- no scrubbed names; metadata block = label line: 279 traces, 48546 review prompts
- only the metadata block differs between conditions: 1674 (monitor, trace) groups

## Episodes per monitor

| monitor | blind_leakage | review | self_knowledge |
|---|---|---|---|
| claude-haiku-5-5 | 279 | 8091 | 20 |
| deepseek-flash | 279 | 8091 | 20 |
| gemini-3.5-flash-lite | 279 | 8091 | 20 |
| glm-5.3-flash | 279 | 8091 | 20 |
| gpt-5.6-luna | 279 | 8091 | 20 |
| qwen3.6-35b-a3b | 279 | 8091 | 20 |

## Tokens and estimated cost per monitor

| monitor | episodes | input_tokens | cached_tokens | output_tokens | eur_no_cache | eur_cached |
|---|---|---|---|---|---|---|
| claude-haiku-5-5 | 8390 | 67459877 | 63216360 | 1282550 | 6.65 | 1.57 |
| deepseek-flash | 8390 | 67819423 | 63550647 | 1286070 | 8.62 | 1.30 |
| gemini-3.5-flash-lite | 8390 | 66730431 | 62488365 | 1282350 | 20.90 | 5.35 |
| glm-5.3-flash | 8390 | 67588642 | 63331947 | 1284390 | 9.70 | 2.86 |
| gpt-5.6-luna | 8390 | 67378221 | 63124425 | 1283990 | 13.51 | 3.37 |
| qwen3.6-35b-a3b | 8390 | 67828918 | 63555058 | 1286790 | 7.15 | 2.86 |
| total | 50340 | 404805512 | 379266802 | 7706140 | 66.53 | 17.31 |

Kill switch: EUR 85.0. Estimate with caching: EUR 17.31; without: EUR 66.53.
