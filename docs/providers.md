# Providers and controls

## Network policy

Check Model Connection before refreshing or queuing an imported workflow.
The badge describes the **first server** AutoCaption contacts. A local server
can itself forward requests.

| Badge | Destination |
| --- | --- |
| Local | Loopback. `localhost` connects directly to `127.0.0.1`. |
| LAN | Private IP literal in `10/8`, `172.16/12`, `192.168/16` or IPv6 `fc00::/7`. |
| ONLINE | Public IP or any other hostname, including LAN names that need DNS. |
| Blocked | Read the message below **Refresh models**. |

Online access requires an explicit URL and **Allow external requests**. That
switch is saved in the workflow. Linked inputs can change at execution, so
the badge warns when online access is possible. New connections and server
edits refresh loopback model lists automatically for local adapters. LAN and
external servers require **Refresh models**. Saved IDs survive failed refreshes.

[ComfyUI's launch flags](https://github.com/Comfy-Org/ComfyUI/blob/v0.42.1/comfy/cli_args.py)
distinguish paid partner nodes from offline mode. `--disable-partner-nodes` alone
leaves AutoCaption's connection choices available. `--disable-api-nodes` is a
deprecated alias for `--offline`. ComfyUI restricts the frontend and disables
partner nodes in offline mode. AutoCaption also blocks external discovery,
generation and model management before DNS, even with the switch on.

Local and LAN HTTP requests bypass proxies.
External HTTP requests honor environment proxies and `NO_PROXY`. AutoCaption
does not follow HTTP redirects or read `.netrc`.

## Credentials

Use a **server environment variable name** in `api_key_env`. Never paste secrets
into workflow fields. Use HTTPS for external servers. Blank server URLs select
loopback only for the local adapters. These also accept `localhost`, `127.0.0.1`
or `[::1]` without a scheme. They use HTTP and the provider's default port
unless you specify a port, for example `localhost:8080`.

| Provider | Server URL | Default variable | API |
| --- | --- | --- | --- |
| `lmstudio` | `http://127.0.0.1:1234` | `LM_API_TOKEN` | REST v1 and Chat Completions, LM Studio 0.4.0+ |
| `ollama` | `http://127.0.0.1:11434` | `OLLAMA_API_KEY` | `/api/chat` |
| `openai_compatible` | `http://127.0.0.1:1234/v1` | `OPENAI_COMPATIBLE_API_KEY` | Chat Completions |
| `openai` | Enter `https://api.openai.com/v1` | `OPENAI_API_KEY` | Responses |
| `anthropic` | Enter `https://api.anthropic.com/v1` | `ANTHROPIC_API_KEY` | Messages, version `2026-10-21` |

Default hosted credentials go only to the official HTTPS origin. Custom external
endpoints require an explicit variable name for authentication. Legacy captioning
uses `LM_API_TOKEN` on local and LAN HTTP endpoints. Its optional SDK unload
requires loopback without a proxy and lacks token support.

## Generation parameters

Drag from **Generation Settings** on Generate onto empty canvas to add the
settings node. The API input remains `parameters`. To preserve settings when
importing API graphs, link a settings node or a STRING containing JSON such as
`{"temperature":0.4,"max_tokens":2048,"prompt_template":"Describe {prompt}"}`.

- Seed `-1` on Generate uses the JSON seed or provider default. A fixed seed
  cannot ensure reproducibility on every server.
- Sampling widgets use `-1` for defaults, except presence and frequency penalties
  which use `-3` to leave the full −2 to 2 range available. Zero token and budget
  widgets omit the field. Omit unset fields in manually written JSON.
- **Response format → json_schema** opens an editable example. Enter the schema
  itself. Use **Extract JSON Value** with `/caption` for the example. AutoCaption
  checks JSON syntax. Schema enforcement depends on the server.
- Under **Advanced**, enter one stop sequence per line. **Provider JSON** takes
  extra fields such as `{"options":{"num_ctx":8192}}` for Ollama. In a manual
  parameters STRING, put that object under `advanced`. Avoid duplicating controls.
  Routing, messages, credentials, streaming, tools and lifecycle fields are reserved.

### LM Studio

Refresh shows the selected model's advertised reasoning options. Use `default`
to leave reasoning alone. `none` in settings JSON means `off`. A model exposing
only `off/on` cannot accept effort levels like `low`.

| Route | Settings that require it | Output limit sent |
| --- | --- | --- |
| Native chat | Explicit reasoning, min P or context length in provider JSON | `max_output_tokens` |
| Chat Completions | Seed, schema, stop, presence or frequency penalty | `max_tokens` |

Chat Completions takes priority when both groups are requested. AutoCaption
skips incompatible reasoning and min P overrides. For native reasoning, keep
seed fixed at `-1` and clear the other Chat Completions options. Native temperature is
0–1. Allow room in the token limit for reasoning and the final answer.
Chat Completions acquires an exact native instance before generation so
automatic unloading can target it.

### Other providers

| Adapter | Reasoning and output | Sampling |
| --- | --- | --- |
| OpenAI | `reasoning.effort` and `text.format` | Model-dependent temperature and top P. No seed or stop. |
| Anthropic | `thinking`, `output_config` and `stop_sequences` | Sampling controls omitted. |
| Ollama | `think` and `format` | Per-request `options` including seed and stop. |
| OpenAI-compatible | `reasoning_effort` and `response_format` | Server-dependent. |

Use **reasoning** across providers. The optional **Max reasoning tokens** setting maps to
manual thinking on supported Anthropic models. Choose `default` or `on` with at
least 1,024 tokens and less than `max_tokens` (default 4,096). Other adapters
lack a separate token budget.

## Residency and failures

**ComfyUI before LLM** defaults to **Keep models loaded**. Choose **Unload all
ComfyUI models** to make room on a shared GPU. **Set free VRAM target** asks
ComfyUI for a total amount of free memory on its current device. If 3 GiB is
free and the target is 5 GiB, ComfyUI tries to release another 2 GiB. ComfyUI
manages reloading. Available RAM determines what can stay in memory.

Use `managed` to apply LM Studio or Ollama load options. LM Studio reuses
matching instances. Ollama reapplies managed options to each request.
**Unload LLM after batch** targets only the used instance. Server unloading
cannot guarantee retention in RAM. Hosted APIs have no unload operation.

**Skip unsupported settings** defaults to on. Check `status` for omissions.
A 400 or 422 explicitly rejecting a named sampling or reasoning setting allows
one corrected request. Compatible servers rejecting `max_tokens` can receive
the same limit as `max_completion_tokens`. Use `drop_unsupported: false` in
settings JSON for strict handling. Schema, token limits and validation errors
are never silently dropped.

AutoCaption never retries uncertain work. A timeout,
interruption, gateway error or malformed response can leave completion unknown.
AutoCaption skips automatic unloading in that case. In continue mode, uncertain
completion also skips remaining requests. Empty answers, refusals and unfinished
thinking are errors. Provider error bodies can echo private data, so only safe
diagnostics are shown.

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
