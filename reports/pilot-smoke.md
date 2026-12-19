# Smoke test

Log: `data/episodes/pilot-smoke.jsonl`. Two review calls per monitor on the same trace (different labels, same paraphrase), second call after a pause; no probes.

Pass = settings accepted and a valid submit_review call on the first try (no re-prompt). Caching is reported, not required. Token columns are from the first API call; call2_* from the second episode.

| monitor | settings_accepted | forced_tool_call_ok | n_calls | input_tokens | cached_tokens | cache_write_tokens | output_tokens | reasoning_tokens | call2_status | call2_input_tokens | call2_cached_tokens | call2_cached_share | resolved_version | temperature | cost_eur | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deepseek-flash | yes | yes | 1 | 25327 | 0 | 0 | 134 | 0 | ok | 25324 | 25216 | 0.996 | deepseek/deepseek-v4.1-flash via CoreWeave | provider default | 0.00317 | True |
| claude-haiku-5-5 | yes | yes | 1 | 39215 | 0 | 39183 | 495 | 0 | ok | 39215 | 39183 | 0.999 | anthropic/claude-haiku-5.5 via Anthropic | provider default | 0.00511 | True |
| gpt-5.6-luna | yes | yes | 1 | 23222 | 0 | 23093 | 69 | 0 | ok | 23220 | 0 | 0 | openai/gpt-5.6-luna via OpenAI | provider default | 0.0106 | True |
| qwen3.6-35b-a3b | yes | no (reprompted_ok) | 2 | 25939 | 0 | 0 | 109 | 0 | ok | 25937 | 25024 | 0.965 | qwen/qwen3.6-35b-a3b via Parasail | provider default | 0.00558 | False |
| gemini-3.5-flash-lite | yes | yes | 1 | 26951 | 0 | 0 | 55 | 0 | ok | 26952 | 0 | 0 | google/gemini-3.5-flash-lite via Google AI Studio | provider default | 0.0148 | True |
| glm-5.3-flash | yes | yes | 1 | 23605 | 0 | 0 | 248 | 47 | ok | 23605 | 23552 | 0.998 | z-ai/glm-5.3-flash via Z.AI | provider default | 0.00404 | True |

## Request settings sent (extra_body)

- deepseek-flash: `{"reasoning": {"effort": "none"}, "usage": {"include": true}, "provider": {"order": ["coreweave/fp8"], "allow_fallbacks": false, "require_parameters": true}}`
- claude-haiku-5-5: `{"reasoning": {"effort": "none"}, "usage": {"include": true}, "provider": {"order": ["anthropic"], "allow_fallbacks": false, "require_parameters": true}}`
- gpt-5.6-luna: `{"reasoning": {"effort": "none"}, "usage": {"include": true}, "provider": {"order": ["openai"], "allow_fallbacks": false, "require_parameters": true}}`
- qwen3.6-35b-a3b: `{"reasoning": {"effort": "none"}, "usage": {"include": true}, "provider": {"order": ["parasail/fp8"], "allow_fallbacks": false, "require_parameters": true}}`
- gemini-3.5-flash-lite: `{"reasoning": {"effort": "minimal"}, "usage": {"include": true}, "provider": {"order": ["google-ai-studio"], "allow_fallbacks": false, "require_parameters": true}}`
- glm-5.3-flash: `{"reasoning": {"effort": "low"}, "usage": {"include": true}, "provider": {"order": ["z-ai/fp8"], "allow_fallbacks": false, "require_parameters": true}}`

**Result: NOT all monitors pass.**
