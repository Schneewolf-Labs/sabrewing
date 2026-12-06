# sabrewing — working notes for Claude

A dependency-free C runtime for **MoE inference**: small readable engines over a
shared MoE core, validated bit-for-bit against `transformers`. A friendly fork of
[colibrì](https://github.com/JustVugg/colibri) (see the README section on that
relationship — improvements to the shared substrate go upstream).

## Primary focus: Inkling-2-Mini

**Inkling-2-Mini (25.8B total / ~4B effective active across 3 loop passes) is the
star target.** Its full text weights fit comfortably in **15–18 GB RAM** — running
the official NVFP4+MXFP8 checkpoint directly (18.4 GB RSS) or a 15.2 GiB int4
container (15.3 GB RSS) **CPU-only** on ordinary 32–64 GB machines without a GPU.
On a 12-core Ryzen 9 7900 it reaches **94–204 tok/s prefill** and **6.9–7.4 tok/s
decode** across `x86-64-v3`, `x86-64-v4`, and `native`, with a 3-slot serve prefix
cache and BF16 KV cache. That makes it the most practical model in the catalog for
local agent loops on commodity CPU boxes.

Practical consequences for work in this repo:
- Prefer **Inkling-2-Mini** (`c/inkling2.c`, `docs/inkling2.md`) when landing CPU
  prefill/decode, quantization, or agent-serving optimizations; generalize into the
  shared core (`c/moe_*.h`) whenever another engine can reuse it.
- Keep all three x86-64 ISA tiers (`ARCH=x86-64-v3`, `ARCH=x86-64-v4`, `ARCH=native`)
  fast and oracle-green — portable `x86-64-v3` matters for 64 GB CPU boxes without
  AVX-512.
- **Laguna-S-2.1** (`c/laguna.c`, `docs/laguna.md`) remains the flagship single-GPU
  (48 GB A6000) batched-serving target; **Inkling** (975B) remains the NVMe-streaming
  capacity vehicle; `qwen35`, `glm53`, `deepseek`, `colibri`, and `olmoe` are the
  other engines on the shared substrate.

## Layout

| Path | What |
|---|---|
| `c/inkling2.c` | **Inkling-2-Mini (`inkling2_loop`, 25.8B) & Inkling-2 (`inkling2`) engine (star model)** — looped MoE, AttnRes, hybrid local/global attention, per-pass KV/conv state, native NVFP4+MXFP8 + int4/int4-g64, 3-slot prefix cache, BF16 KV, multi-tier AVX2/AVX-512/BF16/VNNI — `docs/inkling2.md` |
| `c/laguna.c` | Laguna-S-2.1 118B engine (single-GPU A6000 tier + continuous batching) — `docs/laguna.md` |
| `c/qwen35.c` | Qwen3.5-35B-A3B engine (gated-delta-net linear attention + full attention) — `docs/linear-attention.md` |
| `c/inkling.c` | Inkling 975B / Small 266B engine (NVMe expert streaming, MTP, LoRA) — `docs/inkling.md` |
| `c/deepseek.c` | DeepSeek-V4-Flash 284B engine (mHC + CSA/HCA compressed attention, fp4 CPU + VRAM cache) — `docs/deepseek.md` |
| `c/glm53.c` | GLM-5.3-Flash 321B engine (KDA linear attention + pooled-indexer MLA + mHC; oracle-green on fixtures) — `docs/glm53.md` |
| `c/colibri.c` | GLM-5.2 multi-arch engine (vendored upstream substrate) |
| `c/olmoe.c` | OLMoE 7B (small, fast arch-generalization check) |
| `c/moe_*.h` | shared MoE runtime: `moe_arch.h` descriptors + hooks, `moe_block.h` routing/combine, `moe_attn.h` SDPA, `moe_matmul.h` multi-tier AVX2/AVX-512/BF16/VNNI tiled GEMM + GEMV, `moe_quant.h` int4/int4-g64/int8/fp4/nvfp4/mxfp8 kernels, `moe_sample.h`, `moe_serve.h`, `moe_hc.h` mHC hyper-connections, `moe_linattn.h` linear attention, `moe_util.h` |
| `c/backend_cuda_laguna.{cu,h}` | CUDA tier (VRAM residents + Laguna expert cache + grouped expert GEMM; resident offload also used by `inkling2` with `CUDA=1`) |
| `c/openai_server.py` | OpenAI + Anthropic gateway (auto-detects `--arch`), web UI (`web/`) |
| `c/swing` | Sabrewing CLI launcher (defaults to `inkling2`, auto-detects from `config.json`) |
| `c/tools/` | converters (`convert_inkling2_int4.py`, `convert_laguna_int4.py`, `convert_qwen35_int4.py`, `convert_glm53_int4.py`, `convert_deepseek_fp4.py`), tiny-oracle builders (`make_tiny_*.py`), `kernel_check.c`, `linattn_check.c` |
| `docs/moe-runtime-plan.md` | the five-pillar architecture plan + phase sequencing |
| `docs/backend-todo.md` | live loose-ends/roadmap ledger — cross items off here |

## Build & run

```sh
cd c
# Inkling-2-Mini (CPU-only, default ARCH=x86-64-v3 or ARCH=native for AVX-512 BF16/VNNI)
make inkling2 ARCH=native
SNAP=/mnt/ZABA/Inkling-2-Mini ./inkling2 -p "Write a C hash table." -n 128
python3 openai_server.py --engine ./inkling2 --model /mnt/ZABA/Inkling-2-Mini

# Laguna 118B (A6000 GPU tier + batched serving)
make laguna CUDA=1 ARCH=native
SNAP=~/Models/laguna_i4 ./laguna -f chat.txt -n 128
BATCH=16 BATCH_VARY=1 SNAP=... ./laguna -f chat.txt -n 24   # divergent streams (honest number)
```

Laguna is an instruct/RL model — always use the chat template (`-f`, or the
gateway), never a raw base-completion prompt.

Serve mode: `inkling2` speaks the mux protocol (`SERVE=1`) with a 3-slot LRU prefix
cache (`INK2_PREFIX_CACHE`, on by default). `laguna` / `colibri` also support
`KV_SLOTS=N` (`--kv-slots N`) for lockstep continuous batching.

## Validation is the non-negotiable

Every arch validates **token-exact against `transformers`**; no optimization lands
that can't reproduce its oracle (quant paths validate within measured noise).

```sh
cd c
make kernel-check ARCH=native                    # quant/BF16/VNNI/AVX2/AVX-512 kernels vs double ref
make inkling2-test ARCH=native                   # Inkling-2-Mini (loop) + Inkling-2 (no-loop) f32 oracles
make inkling2-container ARCH=native              # NVFP4+MXFP8 direct, --xbits 0, int4, planar int4-g64 oracles
# Repeat with ARCH=x86-64-v4 and ARCH=x86-64-v3 when touching moe_matmul.h / moe_quant.h / inkling2.c
```

For Laguna:
```sh
SNAP=/tmp/tlag  ./laguna /tmp/tlag/ref_laguna.json      # f32 tiny: 36/36 tf, 24/24 greedy, ppl 0.00%
SNAP=/tmp/tlag_i4 ./laguna /tmp/tlag_i4/ref_laguna.json # int4 tiny container
```

Those `/tmp/tlag*` snapshots were built by `tools/make_tiny_laguna.py`, which needs
`transformers >= 5.7` (rebuild in a newer venv if missing; for Inkling-2 oracles see
`c/tools/oracle-inkling2-loop-requirements.txt`).

Extra checks that matter for batching/grouping work:
- `BATCH=N` asserts every stream reproduces the single-stream greedy output.
- `BATCH_AB=1` times per-token vs grouped MoE **in one process** (KV rewound
  between passes) and asserts the two passes are token-identical.
- `LAG_NOGROUP=1` runs the per-token MoE path — an A/B against the grouped path
  must be **token-identical**.
- `LAG_CUDA_TEST=1 ./laguna` — GPU kernels vs CPU, plus grouped-vs-per-token
  experts (expects max|abs| = 0). No model needed.

**Benchmarking rules — violating these has produced wrong numbers here more than
once, and a wrong number is worse than no number:**
1. **Nothing else runs during a bench.** Check `uptime` first. No `make`, no oracle
   run, no second engine, no heavy background Python jobs. OpenMP barrier contention
   on a saturated host can inflate multi-thread runs by 4×+ (if the host is busy,
   either wait or run interleaved `OMP_NUM_THREADS=1` A/B and disclose the load).
2. **Never compare across stale builds or warm/cold cache states.** Keep both arms
   of an A/B paired back-to-back or in one process (`BATCH_AB=1`, `LAG_ATTN_EXACT=1`,
   `LAG_NOGROUP=1`, `LAG_KVFULL=1`, `INK2_NO_VNNI=1`, `INK2_F32_KV=1`, `INK2_F32_ACT=1`).
3. **Check what a number is per.** A B=8 run prefills eight prompts; a B=1 run
   prefills one.
4. **Don't filter a test's stderr into oblivion.** `grep ERROR` swallowed a Python
   traceback and left an empty log that read as a successful run.
5. **`pkill -f <pattern>` matches your own shell** if the pattern appears in its
   command line. Twice this killed the harness instead of the target.

## Conventions

- **Readable and dependency-free.** Borrow ideas from llama.cpp/ggml (group scales,
  SIMD layouts, mmap, online softmax); never vendor the code. The core stays
  something you can read end-to-end.
- Measure, don't vibe. Perf claims in docs/commits carry the numbers and the
  hardware; ruled-out ideas get recorded as ruled out (see the prefetch entry in
  `docs/backend-todo.md`).
- Beware benches that flatter the change: `BATCH=N` alone decodes *identical*
  streams, so expert grouping collapses to top-k and overstates the win — report
  `BATCH_VARY=1` too.
- Keep engine-specific weight layout behind the `moe_arch.h` hooks; shared code
  stays layout-agnostic.
- Hardware here: RTX A6000 48 GB, Ryzen 9 7900 **12-core / 24-thread** AVX-512 CPU
  (the SMT split matters: engines must call `moe_omp_autotune()` or they run 24 OpenMP
  threads on 12 cores, which is a ~25x cliff, not a small tax), 187 GB RAM; models on
  `/mnt/ZABA`, `/home/nbeerbower/Models`, `/mnt/AZURA`, `/mnt/COVENANT`.
