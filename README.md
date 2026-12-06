# sabrewing

**Open MoE models on hardware you own — starting with Inkling-2-Mini on CPU.** A
pure-C, dependency-free inference engine for mixture-of-experts LLMs, with an
OpenAI- and Anthropic-compatible API and a browser chat UI in front. No Python in
the inference path, no frameworks, no cluster. Validated **token-exact** against
HuggingFace `transformers`.

Its star model is **[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**
(25.8B looped MoE, ~4B effective active parameters across 3 loop passes): it runs
**CPU-only in 15–18 GB RAM** right off the shipped NVFP4+MXFP8 checkpoint (or a
15.2 GiB int4 container) at **94–204 tok/s prefill** and **~7 tok/s decode** on a
12-core desktop CPU, and scales cleanly onto a single GPU (`CUDA=1`) — from **2.3 GB**
dense-only offload (**17–20 tok/s**) and **9 GB** loop-core offload (**36–42 tok/s**) up
to **1,453–1,587 tok/s prefill** and **72.5–75.1 tok/s decode** full-GPU on an RTX A6000.
The same shared runtime scales up to a 118B coding model on one 48 GB GPU (`laguna`) and a
975B model streamed from NVMe (`inkling`).

*A sabrewing (**Campylopterus**) is one of the largest hummingbirds. This project
is a fork of [JustVugg/colibrì](https://github.com/JustVugg/colibri) — colibrì
being Italian for hummingbird — grown to carry heavier models. It was built on a
machine named `sabre`, and the name was sitting right there.*

## Supported models

Each model is a small standalone engine over a shared MoE runtime (see
[Architecture](#the-moe-native-runtime)). All are validated token-exact against a
tiny-model `transformers` oracle.

| Engine | Model | Size (total / active) | Notes |
|---|---|---|---|
| **`inkling2`** | **[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** ★ | 25.8B / ~4B eff. (3 loop passes) | **Star model.** Looped MoE (`inkling2_loop`, also runs plain `inkling2`), AttnRes + hybrid local/global attention. Runs native **NVFP4+MXFP8** directly (18.4 GB RSS / 18.0 GB VRAM) or `int4-g64` / `int4` (15.3 GB RSS / 14.7 GB VRAM): **CPU-only** up to **204 tok/s prefill / 7.4 tok/s decode**, or **`CUDA=1`** (full-GPU & loop-aware partial offload) up to **1,587 tok/s prefill / 75.1 tok/s decode** on RTX A6000 ([docs](docs/inkling2.md)) |
| `laguna` | [Poolside Laguna-S-2.1](https://huggingface.co/poolside/Laguna-S-2.1) | 118B / 8B | Agentic coding model; **fits one 48 GB GPU** with batched serving + group-by-expert CUDA kernels. YaRN + sliding attention, softplus gate, 256 experts top-10 + shared ([docs](docs/laguna.md)) |
| `qwen35` | [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) | 35B / 3B | Hybrid gated-delta-net linear attention (30 of 40 layers) + full attention, 256 experts top-8 + shared ([docs](docs/linear-attention.md), [bench](docs/engine-comparison.md)) |
| `inkling` | [Thinking Machines Inkling](https://huggingface.co/thinkingmachines/Inkling) | 975B / 41B | Streamed from NVMe on a workstation. Learned rel-bias, short-convs, MTP, LoRA ([docs](docs/inkling.md)) |
| `inkling` | [Inkling-Small](https://huggingface.co/thinkingmachines/Inkling-Small) | ~266B / ~10B | Same engine, no code changes — a pure scale-down. 131 GiB int4 fits in RAM ([docs](docs/inkling.md)) |
| `glm53` | [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | 321B / 18B | KDA linear attention (34 of 45 layers) + NoPE MLA behind a pooled sparse indexer, mHC. 33 KB/token of KV. Oracle-green and container-checked on fixtures; not yet run on the real checkpoint ([docs](docs/glm53.md)) |
| `deepseek` | [DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) | 284B / 13B | mHC hyper-connections, CSA/HCA compressed attention + Lightning Indexer, hash-MoE. Runs the shipped fp4 checkpoint (CPU + VRAM expert cache); no batching yet ([docs](docs/deepseek.md)) |
| `colibri` | GLM-5.2 (and the upstream arch family) | — | The multi-arch engine sabrewing forks from; MLA + DSA indexer |
| `olmoe` | [OLMoE-1B-7B](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct) | 7B / 1B | Softmax router, whole-vector QK-norm |

Native **Inkling-2-Mini** ([`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini))
runs directly with zero conversion. Pre-converted int4 weights on the Hub:
[`sabrewing-engine/Inkling-2-Mini-sabrewing-int4`](https://huggingface.co/sabrewing-engine/Inkling-2-Mini-sabrewing-int4),
[`nbeerbower/Laguna-S-2.1-colibri-int4`](https://huggingface.co/nbeerbower/Laguna-S-2.1-colibri-int4),
[`nbeerbower/Inkling-colibri-int4`](https://huggingface.co/nbeerbower/Inkling-colibri-int4),
[`sabrewing-engine/Inkling-Small-colibri-int4`](https://huggingface.co/sabrewing-engine/Inkling-Small-colibri-int4).

## Quickstart

### Inkling-2-Mini (CPU-only 15–18 GB RAM, or `CUDA=1` full / partial GPU)

```sh
git clone git@github.com:Schneewolf-Labs/sabrewing.git && cd sabrewing/c

# Build CPU-only (`ARCH=native` unlocks AVX-512 BF16/VNNI; default `ARCH=x86-64-v3` is portable AVX2)
make inkling2 ARCH=native
# Or with full-GPU + loop-aware partial-layer CUDA backend (pure CUDA + sm_80+ BF16 WMMA, zero cuBLAS)
make inkling2 CUDA=1 ARCH=native

# Option A: run the official NVFP4+MXFP8 checkpoint directly (zero conversion, ~18.4 GB RSS / 18.0 GB VRAM)
hf download thinkingmachines/Inkling-2-Mini --local-dir ~/models/Inkling-2-Mini
SNAP=~/models/Inkling-2-Mini ./inkling2 -p "Write a C function for binary search." -n 128

# Partial GPU offload for 8–16 GB GPUs (auto-prioritizes the 3x looped core layers 6..17 first)
INK2_CUDA_GB=10 SNAP=~/models/Inkling-2-Mini ./inkling2 -p "Write a C function for binary search." -n 128

# Option B: pre-converted int4 (~15.3 GB RSS / 14.7 GB VRAM — fits a 16 GB GPU in full)
hf download sabrewing-engine/Inkling-2-Mini-sabrewing-int4 --local-dir ~/models/inkling2_mini_i4
SNAP=~/models/inkling2_mini_i4 ./inkling2 -p "Write a C function for binary search." -n 128

# OpenAI + Anthropic API + web chat UI on http://127.0.0.1:8000 (auto-detects inkling2)
python3 openai_server.py --engine ./inkling2 --model ~/models/Inkling-2-Mini
```

See [`docs/inkling2.md`](docs/inkling2.md) for all `INK2_*` tuning knobs, planar
`int4-g64` conversion (2-way compatible with upstream `colibri`), prefix caching,
and per-tier CPU build details.

### Laguna 118B (single 48 GB GPU)

```sh
hf download nbeerbower/Laguna-S-2.1-colibri-int4 --local-dir ~/models/laguna_i4
make laguna CUDA=1 ARCH=native            # GPU tier (or `make laguna` for CPU)

# OpenAI + Anthropic API + continuous batching (--kv-slots 8)
python3 openai_server.py --arch laguna --engine ./laguna --model ~/models/laguna_i4 --kv-slots 8
```

See [`docs/laguna.md`](docs/laguna.md) for GPU-tier knobs (`RES8=1`, `LAG_IDOT=1`,
`BATCH=N`) and [`docs/inkling.md`](docs/inkling.md) for the 975B NVMe-streaming setup.

## What it does

- **Fast CPU-first MoE inference** — multi-tier x86-64 SIMD kernels across
  `ARCH=x86-64-v3` (AVX2+FMA `4×3` tiled GEMM), `ARCH=x86-64-v4` (AVX-512 `4×4`),
  and `ARCH=native` (AVX-512 BF16 `vdpbf16ps` + VNNI `vpdpbusd`). Inkling-2-Mini
  runs directly on native NVFP4+MXFP8 or int4 with a default **BF16 KV cache**,
  **512-token chunked prefill**, and a **3-slot LRU serve prefix cache** for
  multi-turn agent loops.
- **Token-exact numerics** — every engine validates bit-for-bit against
  `transformers` via a tiny-model oracle; the quantized kernels validate against a
  double-precision reference (`make kernel-check`). No "fast but subtly wrong."
- **Scales up when you have more hardware** — int4 experts + bf16/int8 residents,
  with a hierarchy that keeps hot weights close: an expert VRAM cache on GPU, a
  RAM cache, and an NVMe stream for the truly enormous. Laguna's 118B fits one
  A6000; Inkling's 975B streams on a 187 GB workstation.
- **Batched serving (Laguna / colibri)** — decode many requests together so
  resident weights and distinct routed experts are read once per step
  (group-by-expert GEMM): **47 tok/s aggregate at batch 32 vs 16 single-stream**,
  every stream bit-identical to single-stream.
- **OpenAI + Anthropic APIs** (`/v1/chat/completions`, `/v1/messages`, streaming,
  reasoning/thinking channels, tool calling) with each model's chat template, plus
  a browser chat UI.

## Performance

Ryzen 9 7900 (12C/24T, AVX-512+BF16+VNNI) · 187 GB DDR5 · RTX A6000 · NVMe.

### Inkling-2-Mini (CPU-only, 12 cores, idle)

Measured on real checkpoints (731-token prompt, `-n 64 -t 0`, `OMP_NUM_THREADS=12`,
default BF16 KV cache):

| Build (`ARCH=`) | ISA Features | Checkpoint | Load | Prefill (731 tok) | Decode (64 tok) | Peak RSS |
|---|---|---|---:|---:|---:|---:|
| `x86-64-v3` | AVX2 + FMA + F16C | NVFP4+MXFP8 | 10.6s | **93.8 tok/s** (7.79s) | **6.85 tok/s** | 18.4 GB |
| `x86-64-v3` | AVX2 + FMA + F16C | `int4` | 5.9s | **92.6 tok/s** (7.90s) | **7.08 tok/s** | 15.3 GB |
| `x86-64-v4` | AVX-512F/BW/DQ/VL | NVFP4+MXFP8 | 10.5s | **102.7 tok/s** (7.11s) | **7.11 tok/s** | 18.4 GB |
| `x86-64-v4` | AVX-512F/BW/DQ/VL | `int4` | 5.8s | **104.5 tok/s** (6.99s) | **7.33 tok/s** | 15.3 GB |
| `native` | AVX-512 + BF16 + VNNI | NVFP4+MXFP8 | 10.6s | **171.1 tok/s** (4.27s) | **7.16 tok/s** | 18.4 GB |
| `native` | AVX-512 + BF16 + VNNI | `int4` (VNNI) | 5.9s | **204.4 tok/s** (3.58s) | **7.38 tok/s** | 15.3 GB |

With the **3-slot serve prefix cache** (`SERVE=1`, `native` `int4`, 12 cores), a
second turn reusing 781 of 842 prompt tokens drops TTFT from **4.17s → 0.71s**
(**5.9× faster**) at 15.4 GB RSS.

### Inkling-2-Mini (`CUDA=1`, RTX A6000 48 GB + Ryzen 9 7900)

Same 731-token prompt (`-n 64 -t 0`, `OMP_NUM_THREADS=12`), pure-CUDA backend with
`sm_80+` BF16 WMMA Tensor Cores, CUDA Graph decode, and loop-aware `passes / bytes`
partial offloading (full sweep in [`docs/inkling2.md`](docs/inkling2.md)):

| Checkpoint | Mode | VRAM | GPU MoE Passes | Prefill (731 tok) | Decode (64 tok) |
|---|---|---:|---|---:|---:|
| NVFP4+MXFP8 | Full GPU | 17.96 GB | 48/48 (100%) | **1,453.1 tok/s** (0.50s) | **72.51 tok/s** |
| NVFP4+MXFP8 | `INK2_CUDA_GB=14` (16 GB GPU) | 13.76 GB | 44/48 (91.7%) | **994.6 tok/s** (0.73s) | **47.01 tok/s** |
| NVFP4+MXFP8 | `INK2_GPU_LAYERS=12` (loop core) | 9.17 GB | 36/48 (75.0%) | **656.5 tok/s** (1.11s) | **35.74 tok/s** |
| NVFP4+MXFP8 | `INK2_GPU_LAYERS=0` (dense only) | 2.29 GB | 0/48 (0%) | **262.1 tok/s** (2.79s) | **17.48 tok/s** |
| `int4` | Full GPU (16 GB GPU) | 14.65 GB | 48/48 (100%) | **1,586.5 tok/s** (0.46s) | **75.05 tok/s** |
| `int4` | `INK2_GPU_LAYERS=12` (loop core) | 8.51 GB | 36/48 (75.0%) | **873.3 tok/s** (0.84s) | **42.35 tok/s** |
| `int4` | `INK2_GPU_LAYERS=0` (dense only) | 2.37 GB | 0/48 (0%) | **388.0 tok/s** (1.88s) | **20.10 tok/s** |

With `SERVE=1` prefix caching on GPU (NVFP4+MXFP8, host-RAM KV/conv snapshots pinning
`0 B` extra VRAM), reusing 741/776 prompt tokens drops TTFT from **789 ms → 279 ms**
at **70.7 tok/s** decode.

### Laguna 118B (single A6000 48 GB)

Single-stream decode is bandwidth/latency-bound at ~12–16 tok/s; batched decode
plus group-by-expert MoE carries aggregate throughput past the batch-16 wall
(all bit-exact):

| Batch | resident-batched | + group-by-expert | divergent streams |
|---|---|---|---|
| 1 | 15.7 | 16.4 | — |
| 8 | 30.5 | **40.9** | 36.0 |
| 16 | 34.0 | **43.2** | 38.4 |
| 32 | 30.3 | **47.2** | 44.3 |

See [`docs/laguna.md`](docs/laguna.md) for methodology (`BATCH_VARY=1`).

### Inkling 975B (NVMe-streamed)

Decode speed tracks expert cache warmth — from ~0.06 tok/s cold to ~2.5 tok/s
once hot experts are pinned (see [`docs/inkling.md`](docs/inkling.md)).

## The MoE-native runtime

The eight engines (`inkling2`, `laguna`, `qwen35`, `inkling`, `glm53`, `deepseek`,
`colibri`, `olmoe`) share one C substrate and diverge only where the architectures
genuinely differ:

- **Shared kernels & core** (`c/moe_*.h`): multi-tier f32/bf16/int4/int8/fp4/fp8
  matmuls (`moe_matmul.h`, `moe_quant.h`), RMSNorm/softmax (`moe_math.h`),
  sampling (`moe_sample.h`), the mux serve protocol (`moe_serve.h`), SDPA
  (`moe_attn.h`), mHC hyper-connections (`moe_hc.h`), linear attention
  (`moe_linattn.h`), and a descriptor-driven MoE block (`moe_block.h`).
- **Per-engine forward** wires those primitives together for each architecture's
  quirks (Inkling-2-Mini's 3-pass loop controllers & Block AttnRes, Laguna's
  softplus gate, Qwen3.5/GLM-5.3's delta-net recurrences, DeepSeek-V4's CSA/HCA).
- **Oracle-gated changes**: every engine's token-exact `transformers` oracle stays
  green as shared kernels evolve.

Design docs: [`docs/moe-runtime-plan.md`](docs/moe-runtime-plan.md) and
[`docs/moe-arch-survey.md`](docs/moe-arch-survey.md).

## `swing` CLI

```sh
swing build [engine] [cuda]   # build an engine (defaults to inkling2; honors ARCH=native)
swing run "prompt" [-n N]     # one-shot generation (auto-detects engine from config.json)
swing api [args...]           # OpenAI/Anthropic API + web UI (port 8000)
swing info                    # model / engine / hardware status
```

Set `SWING_MODEL=<dir>` (or `COLI_MODEL`); set `SWING_ENGINE=<name>` to override
auto-detection.

## Roadmap

- **Inkling-2-Mini CPU decode & quant** — push single-stream CPU decode past 7.4 tok/s
  (resident/head quantization, weight layout/prefetch tuning) and measure real-checkpoint
  perplexity delta across native NVFP4+MXFP8, planar `int4-g64`, and per-row `int4`
- **Inkling-2-Mini GPU continuous batching** — multi-request batched decode
  (`KV_SLOTS` / `BATCH=N`) on top of `backend_cuda_ink2` alongside `laguna`
- **Unified/paged KV cache** — shared KV cells across sequences instead of a
  reserved buffer per slot ([`docs/kv-cache-design.md`](docs/kv-cache-design.md))
- **Online-softmax attention + int8 KV** ([`docs/llamacpp-notes.md`](docs/llamacpp-notes.md))
- **Tensor-core int8/bf16 GPU GEMM** — closes the prefill gap measured in
  [`docs/engine-comparison.md`](docs/engine-comparison.md)
- **DeepSeek-V4.1-Flash** — scoped against DeepInfer in
  [`docs/deepseek.md`](docs/deepseek.md#v41-flash-what-changes)
- More of the hummingbird catalog as open MoE models land

## Relationship to colibrì

sabrewing is a friendly fork, not a rival. The upstream engine (`c/colibri.c`)
ships here and works; the substrate this fork stands on — expert streaming, the
planar `int4-g64` container, the oracle-validation culture — is colibrì's design,
and improvements that belong upstream go upstream. Licensed
[Apache 2.0](LICENSE), same as upstream.

---

A [Schneewolf Labs](https://huggingface.co/schneewolflabs) project.
