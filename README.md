# sabrewing

**Open MoE models on hardware you own — starting with Inkling-2-Mini on CPU.** A
pure-C, dependency-free inference engine for mixture-of-experts LLMs, with an
OpenAI- and Anthropic-compatible API and a browser chat UI in front. No Python in
the inference path, no frameworks, no cluster. Validated **token-exact** against
HuggingFace `transformers`.

Its star model is **[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**
(25.8B looped MoE, ~4B effective active parameters across 3 loop passes): it runs
**CPU-only in 15–18 GB RAM** right off the shipped NVFP4+MXFP8 checkpoint (or a
15.2 GiB int4 container) at **163–201 tok/s prefill**, **9.5–10.0 tok/s single-stream decode**,
and up to **49.2 agg tok/s** batched (`KV_SLOTS=8`) on a 12-core desktop CPU, and scales
cleanly onto a single GPU (`CUDA=1`) — from **1.3 GB** dense-only offload (**18–22 tok/s**)
and **7.5–8.2 GB** loop-core offload (**41–49 tok/s**) up to **1,832–1,973 tok/s prefill**,
**108–112 tok/s single-stream decode**, and **179–214 agg tok/s** batched (`KV_SLOTS=8`)
full-GPU on an RTX A6000.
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
| **`inkling2`** | **[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** ★ | 25.8B / ~4B eff. (3 loop passes) | **Star model.** Looped MoE (`inkling2_loop`, also runs plain `inkling2`), AttnRes + hybrid local/global attention. Runs native **NVFP4+MXFP8** directly (18.2 GB RSS / 17.0 GB VRAM) or `int4-g64` / `int4` (15.1 GB RSS / 13.7 GB VRAM): **CPU-only** up to **201 tok/s prefill / 10.0 tok/s decode** (**49.2 agg tok/s** at `KV_SLOTS=8`), or **`CUDA=1`** (full-GPU & loop-aware partial offload) up to **1,973 tok/s prefill / 112 tok/s decode** (**214 agg tok/s** at `KV_SLOTS=8`) on RTX A6000 ([docs](docs/inkling2.md)) |
| `laguna` | [Poolside Laguna-S-2.1](https://huggingface.co/poolside/Laguna-S-2.1) | 118B / 8B | Agentic coding model; **fits one 48 GB GPU** with batched serving + group-by-expert CUDA kernels. YaRN + sliding attention, softplus gate, 256 experts top-10 + shared ([docs](docs/laguna.md)) |
| `qwen4` | [Kintsugi-Qwen4-35B-A3B](https://huggingface.co/schneewolflabs/Kintsugi-Qwen4-35B-A3B) | 35B / 3B | Hybrid Gated DeltaNet linear attention (30/40 layers) + QSA sparse full attention (10/40), Hyper-Connections (hc=4), PLE n-gram conv, 256 experts top-8 + shared. Pure-CUDA `sm_80+` BF16 WMMA backend (18.9 GB VRAM): **2,484 tok/s** (157 tok) / **3,822 tok/s** (589 tok) prefill, **126–130 tok/s** decode on RTX A6000 (beating `llama.cpp` on prefill & decode); **CPU-only** up to **111 tok/s prefill / 11.0 tok/s (Q8) / 16.3 tok/s (`Q4_DENSE_Q4=1`) decode** on 12 cores |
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
[`schneewolflabs/Kintsugi-Qwen4-35B-A3B-sabrewing-int4`](https://huggingface.co/schneewolflabs/Kintsugi-Qwen4-35B-A3B-sabrewing-int4),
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

# OpenAI + Anthropic API + web chat UI on http://127.0.0.1:8000 (auto-detects inkling2; add --kv-slots 4..8 for continuous batching)
python3 openai_server.py --engine ./inkling2 --model ~/models/Inkling-2-Mini --kv-slots 4
```

See [`docs/inkling2.md`](docs/inkling2.md) for all `INK2_*` tuning knobs, planar
`int4-g64` conversion (2-way compatible with upstream `colibri`), prefix caching,
and per-tier CPU build details.

### Qwen4-MoE (`Kintsugi-Qwen4-35B-A3B`, single 24–48 GB GPU)

```sh
hf download schneewolflabs/Kintsugi-Qwen4-35B-A3B-sabrewing-int4 --local-dir ~/models/kintsugi_qwen4_i4
make qwen4 CUDA=1 ARCH=native            # pure CUDA + sm_80+ BF16 WMMA, zero cuBLAS (18.9 GB VRAM)

SNAP=~/models/kintsugi_qwen4_i4 ./qwen4 -p "Write a C function for binary search." -n 128
# Or OpenAI + Anthropic API + web chat UI on http://127.0.0.1:8000
python3 openai_server.py --engine ./qwen4 --model ~/models/kintsugi_qwen4_i4
```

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
- **Batched serving (`inkling2` / `laguna` / `colibri`)** — continuous batching
  (`KV_SLOTS=2..16` / `--kv-slots N`) decodes concurrent requests together so dense
  weights and shared routed experts are read once per step: **Inkling-2-Mini** reaches
  **49.2 agg tok/s** on 12-core CPU and **214.3 agg tok/s** on RTX A6000 (`B = 8`);
  **Laguna 118B** reaches **47.2 agg tok/s** at batch 32 vs 16 single-stream.
- **OpenAI + Anthropic APIs** (`/v1/chat/completions`, `/v1/messages`, streaming,
  reasoning/thinking channels, tool calling) with each model's chat template, plus
  a browser chat UI.

## Performance

Ryzen 9 7900 (12C/24T, AVX-512+BF16+VNNI) · 187 GB DDR5 · RTX A6000 · NVMe.

### Inkling-2-Mini (`CUDA=1` & CPU-only, RTX A6000 48 GB + Ryzen 9 7900)

Measured on real checkpoints (1,396-token prompt, `-n 64 -t 0`, `OMP_NUM_THREADS=12`,
default dense Q8_0 + BF16 KV cache + CUDA Graph, pure-CUDA `sm_80+` BF16 WMMA Tensor Cores
and loop-aware `passes / bytes` partial offloading; full sweep in [`docs/inkling2.md`](docs/inkling2.md)):

| Checkpoint | Mode | VRAM | GPU MoE Passes | Prefill (1,396 tok) | Decode (64 tok) |
|---|---|---:|---|---:|---:|
| NVFP4+MXFP8 | Full GPU | 16.96 GB | 48/48 (100%) | **1,973.3 tok/s** (0.71s) | **97.48 tok/s** *(107.6 short ctx)* |
| NVFP4+MXFP8 | `INK2_CUDA_GB=14` (16 GB GPU) | 13.81 GB | 45/48 (93.8%) | **1,336.8 tok/s** (1.04s) | **61.77 tok/s** |
| NVFP4+MXFP8 | `INK2_GPU_LAYERS=12` (loop core) | 8.17 GB | 36/48 (75.0%) | **712.6 tok/s** (1.96s) | **41.20 tok/s** |
| NVFP4+MXFP8 | `INK2_GPU_LAYERS=0` (dense only) | 1.29 GB | 0/48 (0%) | **262.7 tok/s** (5.31s) | **18.49 tok/s** |
| NVFP4+MXFP8 | CPU-only (`INK2_NOCUDA=1`, 12C) | 0 GB | — (18.1 GB RSS) | **163.0 tok/s** (8.57s) | **9.46 tok/s** |
| `int4` | Full GPU (16 GB GPU) | 13.69 GB | 48/48 (100%) | **1,832.1 tok/s** (0.76s) | **101.29 tok/s** *(112.4 short ctx)* |
| `int4` | `INK2_GPU_LAYERS=12` (loop core) | 7.54 GB | 36/48 (75.0%) | **920.1 tok/s** (1.52s) | **49.49 tok/s** |
| `int4` | `INK2_GPU_LAYERS=0` (dense only) | 1.40 GB | 0/48 (0%) | **374.4 tok/s** (3.73s) | **21.55 tok/s** |
| `int4` | CPU-only (`INK2_NOCUDA=1`, 12C) | 0 GB | — (15.0 GB RSS) | **201.3 tok/s** (6.93s) | **9.74 tok/s** |

**Continuous batching (`KV_SLOTS` / `INK2_BATCH_BENCH`, short context):**

| Batch `B` | GPU NVFP4+MXFP8 (agg / stream) | GPU `int4` (agg / stream) | CPU NVFP4+MXFP8 (agg / stream) | CPU `int4` (agg / stream) |
|---:|---:|---:|---:|---:|
| 1 | **107.6** / 107.6 tok/s | **112.4** / 112.4 tok/s | **9.87** / 9.87 tok/s | **10.04** / 10.04 tok/s |
| 2 | **124.0** / 62.0 tok/s | **137.8** / 68.9 tok/s | **14.10** / 7.05 tok/s | **14.81** / 7.41 tok/s |
| 4 | **153.8** / 38.4 tok/s | **180.5** / 45.1 tok/s | **24.30** / 6.08 tok/s | **26.63** / 6.66 tok/s |
| 8 | **178.5** / 22.3 tok/s | **214.3** / 26.8 tok/s | **44.51** / 5.56 tok/s | **49.15** / 6.14 tok/s |

See [`docs/inkling2.md`](docs/inkling2.md) for the per-ISA CPU tier sweep
(`ARCH=x86-64-v3`, `x86-64-v4`, `native`), prefix cache TTFT measurements, and all `INK2_*` knobs.

### Qwen4-MoE (`Kintsugi-Qwen4-35B-A3B` int4, RTX A6000 48 GB)

Pure-CUDA zero-dependency backend (`backend_cuda_qwen4.cu`, 18.9 GB VRAM, Q8_0
residents + int4 MoE experts, CUDA Graph decode, chunked WMMA Gated DeltaNet,
FlashAttention-2 WMMA SDPA, Marlin-style BF16 Q4 MoE) vs `llama.cpp` (`Qwen4-35B-A3B-UD-Q4_K_XL`):

| Benchmark | `llama.cpp` | `sabrewing` (`qwen4`) | Delta |
|---|---:|---:|---:|
| GPU Prefill (157 tok / `pp128`) | 1,854 tok/s | **2,484.3 tok/s** | **+34.0%** |
| GPU Prefill (589 tok / `pp512`) | 3,279 tok/s | **3,822.3 tok/s** | **+16.6%** |
| GPU Decode (`tg128`, single-stream) | 112.25 tok/s | **126–130 tok/s** | **+15%** |
| CPU-only (`NOCUDA=1`, 12C, Q8_0 / `Q4_DENSE_Q4=1`) | — | **107–111 tok/s prefill · 11.0 / 16.3 tok/s decode** | — |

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

The nine engines (`inkling2`, `qwen4`, `laguna`, `qwen35`, `inkling`, `glm53`, `deepseek`,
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
