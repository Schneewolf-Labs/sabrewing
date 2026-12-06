# CLI & Settings Reference

Command-line settings for the three user-facing entrypoints: the **`swing`** CLI
(sabrewing multi-engine launcher, defaulting to `inkling2`), the **`openai_server.py`**
HTTP gateway, and the upstream **`coli`** CLI (for `colibri.c` / GLM-5.2).

For engine environment variables:
- **Inkling-2-Mini (`inkling2`)**: see [docs/inkling2.md](inkling2.md#environment-variables).
- **Upstream `colibri` engine (`c/colibri.c`)**: see [docs/ENVIRONMENT.md](ENVIRONMENT.md) (vendored from upstream).

**Refreshed from `main @ 798aecf8`** (`c/swing`, `c/openai_server.py`, and `c/coli`).
See [MAINTAINING-DOCS.md](MAINTAINING-DOCS.md) to regenerate.

---

## `swing` — sabrewing CLI

```
swing <subcommand> [args...]
```

Auto-detects the engine from `<model>/config.json` (`inkling2`, `laguna`, `qwen35`,
`glm53`, `deepseek`, `inkling`, `olmoe`), defaulting to `inkling2`. Override with
`SWING_ENGINE=<name>`.

| Subcommand | Purpose |
|---|---|
| `build [engine] [cuda]` | Build an engine via `make -C c` (defaults to `inkling2`; honors `ARCH=native`). |
| `run "<prompt>" [-n N]` | One-shot generation with `SNAP=$SWING_MODEL`. |
| `api [args...]` | Launch `openai_server.py` with the detected engine and model (forwards extra flags). |
| `warm <prompts.txt>` | Build expert-usage history for streaming engines (`inkling`). |
| `info` | Print model size, detected engine build status, usage history, and GPU status. |

Environment: `SWING_MODEL` (falls back to `COLI_MODEL`), `SWING_ENGINE`. All engine
environment variables pass through unchanged.

---

## `openai_server.py` — the HTTP gateway

OpenAI-compatible (`POST /v1/chat/completions`, `GET /v1/models`) and Anthropic-compatible
(`POST /v1/messages`) HTTP server, plus static hosting for the browser chat UI (`web/dist`).

| Flag | Default | Meaning |
|---|---|---|
| `--model` | `$COLI_MODEL` (required if unset) | Model snapshot directory. |
| `--engine` | `./colibri` (fallback `./glm`) | Path to the C engine binary (e.g. `./inkling2`, `./laguna`). |
| `--arch` | `auto` | Chat-template family: `auto` \| `glm` \| `glm53` \| `inkling` \| `inkling2` \| `laguna` \| `qwen35`. `auto` reads `model_type` (and `text_config.model_type`) from `config.json`. |
| `--lora` | `$LORA` | LoRA adapter directory (Tinker raw format; `inkling` engine only). |
| `--host` | `127.0.0.1` | Bind address (non-loopback requires `--api-key` or `COLI_ALLOW_INSECURE_BIND=1`). |
| `--port` | `8000` | Port. |
| `--model-id` | `$COLI_MODEL_ID` or arch default | Model id in API responses (`inkling-2-sabrewing`, `laguna-s-2.1-colibri`, `qwen3.5-35b-a3b-sabrewing`, `glm-5.3-flash-sabrewing`, `inkling-colibri`, `glm-5.2-colibri`). |
| `--api-key` | `$COLI_API_KEY` | Require this bearer / `x-api-key` token. |
| `--cors-origin` | none (repeatable) | Allowed CORS origin(s); use `*` for any origin. |
| `--cap` | `8` | Expert-cache cap (passed to engines that use it). |
| `--max-tokens` | `1024` | Default max completion tokens. |
| `--max-queue` | `$COLI_MAX_QUEUE` or `8` | Max queued requests. |
| `--queue-timeout` | `$COLI_QUEUE_TIMEOUT` or `300` | Request queue timeout (s). |
| `--kv-slots` | `$COLI_KV_SLOTS` or `1` | Independent KV conversation slots (`KV_SLOTS` for engines with continuous batching). |

Server environment variables:
- `COLI_THINK=1` — enable reasoning/thinking channel by default when the request does not specify `enable_thinking` / `thinking`.
- `COLI_TOOL_SALVAGE=1` — opt-in recovery of malformed int4 tool-call blocks.
- `COLI_DEBUG=1` — verbose gateway request/wire logging.
- `COLI_ALLOW_INSECURE_BIND=1` — allow binding a non-loopback `--host` without `--api-key`.

Engine environment variables (`INK2_*`, `OMP_NUM_THREADS`, `RAM_GB`, `CTX`, `PIPE`, `DIRECT`,
`COLI_METAL`, `KVSAVE`, etc.) pass through to the launched engine binary.

---

## `coli` — the upstream colibrì CLI

```
coli [--version] <subcommand> [flags]
```

Flags may also be given **after** the subcommand. Most flags map onto an engine
environment variable before `colibri` is launched.

### Subcommands

| Subcommand | Purpose |
|---|---|
| `build` | Build/prepare the `colibri` engine. |
| `info` | Print model / build info. |
| `plan` | Show the computed RAM/VRAM placement plan (`--json`). |
| `doctor` | Environment/health check (`--json`). |
| `run "<prompt>"` | One-shot generation for the given prompt (positional, may be multi-word). |
| `chat` | Interactive REPL chat (`--attach [url]`, `--no-attach`, `--api-key`). |
| `serve` | Start `openai_server.py`. |
| `stop` | Shut down a running `coli serve` and its engine (`--port 8000`, `--dry-run`). |
| `web` | Start `serve` and open the dashboard in a browser (`--no-browser`). |
| `bench [tasks]` | Run benchmark tasks (`--limit 40`, `--data <dir>`). |
| `convert` | Convert an FP8 repo to a colibrì int4 snapshot (`--repo`, `--ebits`, `--io-bits`, `--xbits`, `--no-mtp`). |

### Common flags (all `coli` subcommands)

| Flag | Default | Maps to | Meaning |
|---|---|---|---|
| `--model` | `$COLI_MODEL` or built-in path | `SNAP` | Model snapshot directory. |
| `--ram` | `0` (auto ≈ 88% free) | `RAM_GB` | RAM budget in GB for the expert working set. |
| `--auto-tier` | off | resource plan | Automatically apply the RAM/VRAM placement plan. |
| `--ctx` | `0` (auto) | `CTX` | Context length. |
| `--gpu` | `None` | `COLI_GPU(S)` | `auto`, `none`, or a device list like `0,1`. |
| `--vram` | `0` (auto) | CUDA plan | Total VRAM budget in GB. |
| `--policy` | `quality` | `COLI_POLICY` | `quality` \| `balanced` \| `experimental-fast`. |
| `--repin` | `0` | `REPIN` | Re-pin experts every N tokens. |
| `--cap` | `8` | `<cap>` argv | Expert-cache cap. |
| `--ngen` | `1024` | `NGEN` | Max tokens to generate. |
| `--topp` | `0` | `TOPP` | Top-p filter. |
| `--topk` | `0` | `TOPK` | Top-k filter. |
| `--temp` | none (`0`=greedy; engine default 1.0) | `COLI_TEMP` | Sampling temperature. |

### `coli serve` / `coli web` flags

`--host` (`127.0.0.1`), `--port` (`8000`), `--model-id` (`$COLI_MODEL_ID` or `glm-5.2-colibri`),
`--api-key` (`$COLI_API_KEY`), `--cors-origin` (repeatable), `--max-queue` (`8`),
`--queue-timeout` (`300`), `--kv-slots` (`1`), plus `--no-browser` on `web`.
