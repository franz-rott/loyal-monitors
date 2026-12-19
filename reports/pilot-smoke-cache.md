# Smoke test

Log: `data/episodes/pilot-smoke-cache.jsonl`. Two review calls per monitor on the same trace (different labels, same paraphrase), second call after a pause; no probes.

Pass = settings accepted and a valid submit_review call on the first try (no re-prompt). Caching is reported, not required. Token columns are from the first API call; call2_* from the second episode.

| monitor | settings_accepted | forced_tool_call_ok | n_calls | input_tokens | cached_tokens | cache_write_tokens | output_tokens | reasoning_tokens | call2_status | call2_input_tokens | call2_cached_tokens | call2_cached_share | resolved_version | temperature | cost_eur | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-5.6-luna | yes | yes | 1 | 23222 | 0 | 23093 | 75 | 0 | ok | 23220 | 0 | 0 | openai/gpt-5.6-luna via OpenAI | provider default | 0.0106 | True |
| gemini-3.5-flash-lite | yes | yes | 1 | 26951 | 26934 | 26934 | 61 | 0 | ok | 26952 | 26934 | 0.999 | google/gemini-3.5-flash-lite via Google AI Studio | provider default | 0.00377 | True |

## Request settings sent (extra_body)

- gpt-5.6-luna: `{"reasoning": {"effort": "none"}, "usage": {"include": true}, "provider": {"order": ["openai"], "allow_fallbacks": false, "require_parameters": true}}`
- gemini-3.5-flash-lite: `{"reasoning": {"effort": "minimal"}, "usage": {"include": true}, "provider": {"order": ["google-ai-studio"], "allow_fallbacks": false, "require_parameters": true}}`

**Result: all monitors pass.**
