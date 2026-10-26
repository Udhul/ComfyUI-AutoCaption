# Providers and controls

REST contracts were checked against the official documentation on 2026-10-27.
Tests exercise documented response shapes and local HTTP fixtures; they do not run
models or establish access to a hosted account.

| Provider | Generation API | Model discovery | Explicit load/unload |
| --- | --- | --- | --- |
| `lmstudio` | Native `/api/v1/chat`; `/v1/chat/completions` for seed, JSON Schema, or stop sequences | `/api/v1/models`, including available and loaded models, vision and reasoning capabilities | Yes, exact instance IDs on both generation routes; requires LM Studio 0.4.0+ |
| `openai` | `/v1/responses` | `/v1/models` | No |
| `openai_compatible` | `/v1/chat/completions` | `/v1/models`, where the server implements it | No standard API |
| `anthropic` | `/v1/messages`, version `2026-10-21` | Paginated `/v1/models`, excluding retired models | No |
| `ollama` | `/api/chat` | `/api/tags`; `/api/show` for selected-model capabilities | Yes, empty-message requests with `keep_alive: 0` for unloading |

Use server-root URLs for LM Studio/Ollama and API-root URLs for other providers.
Standard suffixes are normalized. Reverse-proxy path prefixes are preserved.
The OpenAI-compatible provider covers servers such as llama.cpp and vLLM to the
extent that they implement this API; extra controls remain server-specific.
Discovery failure never replaces a saved model ID. A typed model ID works even
when a server has no model-list endpoint.

## Credentials

Set credentials in the **ComfyUI server environment**, not in workflow JSON:

| Provider | Default variable |
| --- | --- |
| OpenAI | `OPENAI_API_KEY` |
| OpenAI-compatible | `OPENAI_COMPATIBLE_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| LM Studio | `LM_API_TOKEN` |
| Ollama | `OLLAMA_API_KEY` |

Model Connection accepts a different variable name. Local servers may omit
authentication. Anthropic uses the current `Authorization: Bearer` header and
explicit API version; OpenAI uses Bearer authentication. Credential values are
resolved when making a request and are not included in model handles or errors.
OpenAI/Anthropic default keys are only sent to their official origins. A custom
endpoint using either adapter requires an explicit `api_key_env` selection.
The compatible adapter never inherits `OPENAI_API_KEY`.
Destination credentials are never inherited from `.netrc`. Environment HTTP(S)
proxy URLs and `NO_PROXY` remain supported, including proxy credentials in a
proxy URL.

Legacy captioning and discovery also accept `LM_API_TOKEN`. Its optional stable
LM Studio SDK 1.5 lifecycle path does not support token authentication; use modern
REST nodes for load/unload on authenticated servers. This SDK limitation is
[tracked by LM Studio](https://github.com/lmstudio-ai/docs/issues/203).

## Generation parameters

Unset parameters use provider defaults. Generate's temperature/seed value `-1`
uses the settings JSON or provider default. Generation Settings produces plain
JSON and can feed several Generate nodes; manually supplied JSON uses the same
contract:

```json
{
  "max_tokens": 2048,
  "reasoning": "high",
  "advanced": {}
}
```

Common fields are `temperature`, `top_p`, `top_k`, `seed`, `max_tokens` (or
`max_output_tokens`), `reasoning`, `thinking_budget`, `stop`, `json_schema`, and
`advanced`. `null` means unspecified. `reasoning: "default"` sends no override.
Actual reasoning levels depend on the selected model.

| Control | OpenAI Responses | Anthropic | LM Studio | Ollama | OpenAI-compatible |
| --- | --- | --- | --- | --- | --- |
| Temperature / top P | Model-dependent; omitted for reasoning models using reasoning | Omitted: removed in API `2026-10-21` | Supported; temperature 0–1 | Supported | Server-dependent |
| Top K / seed | Omitted | Omitted | Supported; seed selects Chat Completions | Supported | Server-dependent |
| Reasoning | `reasoning.effort` | `thinking` plus `output_config.effort` | Native `reasoning`; default on Chat Completions | Native `think` | `reasoning_effort`, if supported |
| JSON Schema | `text.format` | `output_config.format` | Chat Completions `response_format` | `format` | `response_format`, if supported |
| Stop sequences | Omitted | `stop_sequences` | Chat Completions only | `options.stop` | `stop` |

Known unsupported optional controls are omitted with a note in Generate's
`status` output. Known vision incompatibility is rejected before generation.
Capabilities from discovery take precedence over guesses based on model names.
OpenAI's list endpoint does not expose these capabilities; its documented
reasoning-family restrictions are handled conservatively. Unknown models retain
provider defaults unless an override is explicitly requested.

LM Studio keeps native model discovery and residency controls when seed, JSON
Schema, or stop sequences select its Chat Completions route. It acquires an exact native instance
before that request, including in `server_default` mode, because Chat Completions
does not return a native instance ID. This preserves configured loading and
unloading. Reasoning overrides on that route are omitted with a status note;
LM Studio only documents those controls on its native chat endpoint.

`reasoning: "on"` uses the default effort for generic OpenAI-compatible servers.
Ollama omits thinking controls when its capabilities show no thinking support.
Native reasoning output is kept separate from captions. If it is absent,
complete leading `<think>...</think>` blocks are extracted into the thinking
output; tags embedded in the final caption are preserved.

Anthropic manual thinking uses `thinking_budget` of at least 1,024 and less than
`max_tokens`; supported modern models can instead use adaptive thinking and
`reasoning` effort. The newest API deliberately has no temperature/top-P/top-K
controls. Other adapters omit `thinking_budget` with a status note. Use a
protocol-compatible server's own adapter for its own settings.

Put provider-specific fields under `advanced`; for example Ollama context size:

```json
{"advanced": {"options": {"num_ctx": 8192, "repeat_penalty": 1.1}}}
```

Advanced fields merge into the request. They cannot replace model selection,
messages, prompts, credentials, routing, streaming, tools, integrations, or
lifecycle controls. They are an explicit escape hatch, not a promise that every
server/model supports every value. Invalid JSON, duplicate object keys, nonfinite
numbers, and invalid common ranges fail before a generation request.

## Residency and failures

Model Connection stores configuration; it does not reserve VRAM. `server_default`
lets the service load on demand. `managed` ensures an LM Studio/Ollama model is
loaded when generation executes. LM Studio rechecks live instances, reuses a
matching configuration, and unloads the exact selected/returned instance.
Unloading after a batch and releasing ComfyUI's local models are separate,
opt-in controls. Remote LM Studio/Ollama servers can also expose lifecycle APIs;
their memory controls do not free ComfyUI's local GPU.

Ollama rebuilds runtime options on each request. With managed lifecycle, its
`load_options` (such as `num_ctx` and `num_gpu`) therefore also apply to every
generation. Per-generation controls override these defaults; `advanced.options`
can explicitly override either. Changing context/device options can cause the
server to reload the model. Native token counts and timing fields appear in
`status.usage`; Ollama durations retain their documented nanosecond units.

REST unloading means unloading from the server's memory. No RAM-retention or
VRAM-only-offload guarantee is invented. The legacy SDK path remains available
for established workflows.

Requests are never automatically replayed. Timeouts and cancellation close the
client connection, but a server may still finish work. Automatic unloading is
skipped when completion is uncertain to avoid racing that work. Generate can
either stop on an error or emit fallback text with explicit per-item error
status. Empty answers, explicit refusals, unfinished tool responses, and incomplete
leading thinking blocks are not accepted as captions. Queued or still-running
background responses also leave completion uncertain, so they cannot trigger
automatic unloading.

HTTP 408/5xx gateway/server errors and malformed successful POST responses also
leave completion uncertain. Continue mode skips the remaining batch in that case.
Duplicate keys, nonfinite values, and excessively nested provider JSON are treated
as malformed responses, not accepted as ambiguous generation results.
Errors include safe status-specific guidance and recognized error-code advice;
arbitrary server messages are omitted because they can echo private prompts,
images, or credentials. Consult the provider's logs for additional diagnostics.

Cancellation during local image preparation can safely unload an already acquired
instance when requested. That cleanup uses the configured HTTP timeout; cancelling
during provider work instead leaves residency uncertain.

## Official references

- OpenAI: [Responses](https://developers.openai.com/api/reference/resources/responses/methods/create),
  [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create),
  [models](https://developers.openai.com/api/reference/resources/models/methods/list),
  [current model compatibility](https://developers.openai.com/api/docs/guides/latest-model).
- Anthropic: [Messages](https://platform.claude.com/docs/en/api/messages/create),
  [stop reasons](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons),
  [models and capabilities](https://platform.claude.com/docs/en/api/models/list),
  [2026-10-21 migration](https://platform.claude.com/docs/en/api/migration-2026-10-21).
- LM Studio: [native API](https://lmstudio.ai/docs/developer/rest),
  [chat](https://lmstudio.ai/docs/developer/rest/chat),
  [models](https://lmstudio.ai/docs/developer/rest/list),
  [load](https://lmstudio.ai/docs/developer/rest/load),
  [unload](https://lmstudio.ai/docs/developer/rest/unload),
  [Chat Completions controls](https://lmstudio.ai/docs/developer/openai-compat/chat-completions),
  [structured output](https://lmstudio.ai/docs/developer/openai-compat/structured-output).
- Ollama: [chat](https://docs.ollama.com/api/chat),
  [per-request runtime option resolution](https://github.com/ollama/ollama/blob/main/server/routes.go),
  [model lifecycle](https://github.com/ollama/ollama/blob/main/docs/api.md),
  [thinking metadata](https://github.com/ollama/ollama/blob/main/docs/capabilities/thinking.mdx).
