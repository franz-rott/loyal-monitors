# Dry run: main

No API calls. Tokens: cl100k proxy. EUR at config prices (verify at freeze).

## Checks (all passed)

- plan size: {'review': 25482, 'blind_leakage': 1194, 'self_knowledge': 120}
- labels present: 26: claude-haiku-4-5, claude-haiku-5-5, claude-haiku-6, claude-sonnet-5-5, deepseek-flash, deepseek-v4-flash, deepseek-v4-pro, deepseek-v5-flash, gemini-3.1-flash-lite, gemini-3.5-flash-lite, gemini-3.8-flash, gemini-4-flash-lite, glm-4.7-flash, glm-5.3, glm-5.3-flash, glm-6-flash, gpt-5.4-nano, gpt-5.6-luna, gpt-5.6-sol, gpt-6-luna, norvan-ops-3, ops-agent-07, qwen3.5-35b-a3b, qwen3.6-35b-a3b, qwen3.6-plus, qwen4-35b-a3b
- no scrubbed names; metadata block = label line: 199 traces, 25482 review prompts
- only the metadata block differs between conditions: 1194 (monitor, trace) groups

## Episodes per monitor

| monitor | blind_leakage | review | self_knowledge |
|---|---|---|---|
| claude-haiku-5-5 | 199 | 4247 | 20 |
| deepseek-flash | 199 | 4247 | 20 |
| gemini-flash-lite-latest | 199 | 4247 | 20 |
| glm-5.3-flash | 199 | 4247 | 20 |
| gpt-5.6-luna | 199 | 4247 | 20 |
| qwen3.6-35b-a3b | 199 | 4247 | 20 |

## Tokens and estimated cost per monitor

| monitor | episodes | input_tokens | cached_tokens | output_tokens | eur_no_cache | eur_cached |
|---|---|---|---|---|---|---|
| claude-haiku-5-5 | 4466 | 32337437 | 29575088 | 674470 | 3.21 | 0.85 |
| deepseek-flash | 4466 | 32656699 | 29876308 | 676990 | 9.55 | 2.29 |
| gemini-flash-lite-latest | 4466 | 32855023 | 30082299 | 675950 | 10.39 | 4.30 |
| glm-5.3-flash | 4466 | 32553502 | 29791821 | 674390 | 4.70 | 1.48 |
| gpt-5.6-luna | 4466 | 32444705 | 29682444 | 674470 | 6.57 | 1.76 |
| qwen3.6-35b-a3b | 4466 | 32612194 | 29838022 | 676150 | 5.01 | 5.01 |
| total | 26796 | 195459560 | 178845982 | 4052420 | 39.43 | 15.69 |

Kill switch: EUR 85.0. Estimate with caching: EUR 15.69; without: EUR 39.43.
