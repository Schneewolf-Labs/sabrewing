# Inkling-2-Mini on sabrewing

[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is sabrewing's
star model: a looped mixture-of-experts model (`inkling2_loop`, natively multimodal —
text-only here, vision tower and MTP skipped at load/conversion) with **25.8B text
parameters** across 24 unique transformer layers executed as **48 effective layers**
via a 3-pass loop over layers `6..18`, `H = 2304`, 128 routed experts (`top-8`,
`I = 1152`, no shared expert, ~2.0B unique / ~4.0B effective active parameters excl.
embeddings), vocab 200,058 (`unembed.weight` padded to 201,024).

Engine: `c/inkling2.c`. It also runs plain non-looped `inkling2` (`loop_p = 1`).
Reference: HuggingFace `transformers` PR #51050 (`Inkling2LoopForCausalLM` /
`Inkling2ForCausalLM`), against which both variants are validated token-exact on tiny
fixtures.

Because the full text model fits comfortably in **15–18 GB RAM**, Inkling-2-Mini runs
**CPU-only** on ordinary 32–64 GB laptops, workstations, and homelab nodes — no GPU
required, and zero weight conversion needed if you run the shipped NVFP4+MXFP8
checkpoint directly.

## What is in a layer

| Component | Inkling-2-Mini | Notes |
|---|---|---|
| Loop schedule | Prefix `0..5`, loop `6..17` × 3 passes, suffix `18..23` (`core_start=6, core_end=18, num_passes=3`) | Shared weights across loop passes, **separate KV and conv state per state layer** (`num_state_layers = 48`) |
| Residuals & loop controllers | Block AttnRes (`n_layers_per_attn_res_block = 6`, `attn_queries` / `mlp_queries` / `output_query`) + `middle_cycle_cross_pass_*` queries + rank-64 `controllers.{attn,k,v,mlp}` (`down/forget/gain`) on looped layers | Separate `q/k/v` AttnRes queries on global layers (`attn_queries` shape `[3, D]`) |
| Attention | Hybrid local (20 layers, `sliding_window_size = 1024`) + global (4 layers: `5, 11, 17, 23`) GQA (`24Q / 8KV`, `head_dim = 128`) with learned relative-position bias (`d_rel = 16`, `rel_extent = 1024`), L2-clipped Q & rel, value norm (no gamma), `gate_attn`, and `attn_sink_proj` | Local layers: static causal short-conv (`k_sconv/v_sconv`, width 4); Global layers: dynamic short-conv (`static_w` + `weight_proj`) + separate `q/k/v_input_norm` + `log_scaling` (`n_floor = 8192, alpha = 0.1`) |
| Residual short-convs | Pre-attention `attn_sconv` and pre-MLP `mlp_sconv` (depthwise causal width 4) | Separate conv history per state layer |
| MoE | Sigmoid router (`route_scale = 8.0`) + `gate.bias` (selection only, renormalized unbiased weights), 128 routed experts (`top-8`) | Softcapped SwiGLU (`mlp_gate_softcap = 4.0`, `mlp_up_softcap = 25.0`); `w13_weight` interleaved `[gate_0, up_0, ...]` in checkpoint, de-interleaved at load/conversion |
| Logits | `unembed.weight` padded to `vocab_size` (201,024), sliced to `unpadded_vocab_size` (200,058) | `final_logit_softcapping = 30.0` |

Both flat text configs (from `save_pretrained()`) and multimodal checkpoints (`text_config` +
`loop_config` + `local_layer_ids`) are parsed directly by `c/inkling2.c` and auto-detected as
`--arch inkling2` by `c/openai_server.py`.

## Building & CPU feature tiers

`c/inkling2.c`, `c/moe_matmul.h`, and `c/moe_quant.h` ship tuned kernels for four
x86-64 ISA tiers (selected with `make -C c inkling2 ARCH=...`):

| Build flag | Target CPUs | What activates |
|---|---|---|
| `ARCH=x86-64-v3` (default) | Any AVX2+FMA CPU (Haswell+, Zen 1/2/3+, portable CI/release builds) | Register-blocked `4×3` AVX2+FMA tiled GEMM, AVX2 `S=1` GEMV for all quant formats (incl. branchless 8-lane E4M3), AVX2 elementwise/SDPA/MoE |
| `ARCH=alderlake` (or `ARCH=native` on AVX-VNNI CPUs) | Intel 12th–15th Gen Core (Alder/Raptor/Meteor/Arrow Lake, AVX2+FMA+`AVX-VNNI`, no AVX-512) | All of `v3` plus 256-bit `vpdpbusd` (`u8 × s8`) `4×3` zero-spill tiled GEMM for `int4` MoE prefill (exact weights), dense `Q8_0`/BF16 attention & gate projections, and `NVFP4`/`MXFP8`/`int4-g64` MoE prefill, plus 256-bit `vpdpbusd` in `i8dot_block` (`INK2_IDOT=1`) |
| `ARCH=x86-64-v4` | AVX-512F/BW/DQ/VL without BF16/VNNI (Skylake-X, Ice Lake, Rocket Lake) | Register-blocked `4×4` AVX-512 F32 tiled GEMM, AVX-512 `S=1` GEMV, grouped-Q SDPA, fused attention & MoE |
| `ARCH=native` | Zen 4 / Sapphire Rapids+ (AVX-512 + `AVX512_BF16` + `AVX512_VNNI`) | All of `v4` plus `vdpbf16ps` BF16 `4×4` tiled GEMM (attention projections + NVFP4/MXFP8/g64 MoE prefill) and `vpdpbusd` (`u8 × s8`) VNNI `4×4` tiled MoE prefill on per-row `int4` |

All five hot tiled GEMM inner loops keep their 12–16 vector accumulators in scalar
register variables (zero stack spills inside the K loop). `moe_omp_autotune()` pins
OpenMP to physical cores by default (override with `OMP_NUM_THREADS`).

## Running the real checkpoint

**Direct native NVFP4+MXFP8 (recommended — zero conversion, zero re-quantization loss):**

```sh
hf download thinkingmachines/Inkling-2-Mini --local-dir ~/models/Inkling-2-Mini
cd c && make inkling2 ARCH=native        # CPU-only (`make inkling2` for portable x86-64-v3)
cd c && make inkling2 CUDA=1 ARCH=native # full-GPU + loop-aware partial-layer CUDA backend
SNAP=~/models/Inkling-2-Mini ./inkling2 -f chat.txt -n 128
python3 openai_server.py --engine ./inkling2 --model ~/models/Inkling-2-Mini
```

**Or use / convert to an int4 container** (planar `int4-g64` default — 2-way compatible with
upstream `colibri` — or legacy per-row `--group 0`; pre-converted per-row int4 is on the Hub at
[`sabrewing-engine/Inkling-2-Mini-sabrewing-int4`](https://huggingface.co/sabrewing-engine/Inkling-2-Mini-sabrewing-int4),
15.2 GiB):

```sh
python3 c/tools/convert_inkling2_int4.py \
    --indir ~/models/Inkling-2-Mini \
    --outdir ~/models/inkling2_mini_g64          # --group 64 (default) or --group 0 (per-row, VNNI prefill)
```

`inkling2.c` auto-detects the expert format per layer (`XF_NVFP4`, `XF_MXFP8`, `XF_Q4G64` via 3D
`.qs`, `XF_Q4` via 2D `.qs`, or `XF_F32`).

### Serving, continuous batching, prefix cache & memory

- **Continuous batching (`SERVE=1 KV_SLOTS=N`, GPU & CPU):** set `KV_SLOTS=2..16` (or pass
  `--kv-slots N` to `c/openai_server.py`) to serve multiple concurrent requests in lockstep
  via `forward_batch()`. Dense projections (`q/k/v/r/ag/sink/o`, `lm_head`, loop gates) and
  shared routed experts are loaded once per batch step; full-GPU batches (`B >= 2`) capture
  and replay a dedicated CUDA Graph. Chunked prefill (`INK2_PREFILL_CHUNK`, default `512` on
  GPU / `128` on CPU) interleaves one prefilling slot per step so active decoders stay
  responsive, and per-slot persistent KV caches reuse exact conversation prefixes alongside
  the shared host-RAM prefix cache.
- **Chunked prefill:** long prompts are processed in bounded chunks so scratch activations
  stay small instead of growing linearly with context length.
- **Default BF16 KV cache & dense Q8_0:** halves KV cache RAM/VRAM and cuts dense weight
  bandwidth (`1.29–1.40 GB` vs `2.3 GB` BF16) with negligible numerical difference. Set
  `INK2_F32_KV=1` for FP32 KV, `INK2_DENSE_BF16=1` for BF16 dense weights, or `EXACT=1` for
  strict double-precision oracle mode.
- **3-slot LRU prefix cache (`SERVE=1`):** automatically snapshots KV + conv + AttnRes
  block state on `<|message_user|>` turn boundaries into host RAM (`0 B` pinned VRAM) and
  reuses the longest matching prefix across multi-turn agent conversations (disable with
  `INK2_PREFIX_CACHE=0`).

### CUDA backend & loop-aware partial offloading (`CUDA=1`)

`c/backend_cuda_ink2.{h,cu}` is a dedicated, zero-dependency CUDA backend (pure CUDA C++
and `sm_80+` BF16 WMMA Tensor Cores via `<mma.h>`, no cuBLAS/CUTLASS) supporting all five
Inkling-2 expert formats (`F32`, `Q4`, `Q4G64`, `NVFP4`, `MXFP8`) end-to-end on GPU:

- **Full-GPU inference:** keeps all dense projections (group-32 Q8_0 by default), KV cache,
  conv states, Block AttnRes buffers, loop controllers, MoE routing/experts, and `lm_head`
  on GPU (`16.96 GB` VRAM for native NVFP4+MXFP8, `13.69 GB` VRAM for `int4`).
  - **Prefill (`S > 1`):** `64×64×64` BF16 WMMA Tensor Core GEMM for dense projections and
    grouped quantized MoE experts (`BM=64`), with branchless ALU FP4/FP8 decoders and
    WMMA Tensor Core FlashAttention SDPA (`sdpa_tc`).
  - **Single-stream decode (`S = 1`):** fused 6-projection Q8_0 attention GEMV (`uint2` +
    `__ldcs`), 4-row/warp Q8_0 `lm_head` (`709 GB/s`, 92% of A6000 peak), multi-SM 2-pass
    Block AttnRes, fused 1-wave router, 4-way K-split MoE down+reduce with `SHFL.IDX`
    warp-register FP4 decode, Split-K (`8×`) online-softmax SDPA with incremental ring-buffer
    slot indexing, and full-pass **CUDA Graph** capture/replay (one `cudaGraphLaunch` per
    token; disable with `INK2_NOGRAPH=1`).
  - **Batched decode (`B = 2..8`):** templated small-S Q8_0/BF16/F32 GEMMs with fused logit
    softcap, active-expert-compacted `2×2` micro-tile grouped MoE kernels (`uint32` zero-tail
    8-weight/lane NVFP4/Q4 and `uint2` MXFP8), per-slot causal conv + Split-K SDPA, and
    full-pass batched **CUDA Graph** capture/replay.
- **Loop-aware partial layer offloading:** when VRAM is tight (or capped via `INK2_CUDA_GB=G`
  or `INK2_GPU_LAYERS=N`), `embed.weight` stays in host RAM, dense Q8 weights + KV + conv
  state stay on GPU (`1.29–1.40 GB` VRAM), and expert layers are placed on GPU in descending
  **`passes / bytes`** order. Because the 12 looped core layers (`6..17`) execute **3× per
  token**, placing just those 12 layers (`7.54–8.17 GB` total VRAM — fits an 8–12 GB GPU)
  puts **36/48 (75%)** of all MoE passes on GPU; on NVFP4+MXFP8, `INK2_CUDA_GB=14`
  (`13.81 GB`) places **21/24 layers (45/48 = 93.8% of MoE passes)** on GPU.
- **Zero-VRAM prefix cache (`SERVE=1`):** `PCSlot` snapshots copy GPU KV/conv state to host
  RAM and restore on prefix hit, pinning `0 B` of extra VRAM between turns.

## Environment variables

Audited directly from `c/inkling2.c`, `c/backend_cuda_ink2.cu`, and `c/moe_util.h`:

| Variable | Default | Effect |
|---|---|---|
| `SNAP` | *(required)* | Model snapshot directory (native NVFP4+MXFP8 or converted container). |
| `SERVE` | unset | Run the `moe_serve.h` mux stdin/stdout serve loop (used by `openai_server.py`). |
| `KV_SLOTS` | `1` | Number of concurrent continuous-batching KV slots (`1..16`, `SERVE=1`; also set via `--kv-slots` in `openai_server.py`). |
| `INK2_PREFILL_CHUNK` | `512` (GPU) / `128` (CPU) | Max prefill tokens per scheduling step in batched `SERVE=1` (`KV_SLOTS > 1`) mode. |
| `EXACT` | unset | Force double-precision reference paths and FP32 KV cache (oracle mode). |
| `SEED` | clock-mixed | Explicit `uint64_t` RNG seed for reproducible sampling. |
| `INK2_F32_KV` | unset (BF16 KV) | Store KV cache in FP32 instead of BF16 (CPU and GPU). |
| `INK2_F32_ACT` | unset (BF16/VNNI/TC) | Disable BF16/VNNI/WMMA prefill activation rounding and dense Q8_0 quantization; run FP32 GEMM instead. |
| `INK2_DENSE_BF16` | unset (dense Q8_0 on) | Keep dense BF16 weights (`q/k/v/r/ag/sink/o`, loop gates, router, `lm_head`) in BF16 instead of group-32 Q8_0 (CPU and GPU). |
| `INK2_NO_VNNI` | unset (VNNI on) | Disable VNNI (`vpdpbusd`) prefill GEMM — both 512-bit AVX-512 VNNI on per-row `int4` and 256-bit AVX-VNNI dense/MoE prefill (falls back to BF16/FP32). |
| `INK2_IDOT` | unset | Opt-in int8-activation dot-product path for `S=1` decode on `int4`/`int4-g64` containers. |
| `INK2_PREFIX_CACHE` | `1` (on) | Enable the 3-slot LRU serve prefix cache (`0` disables). |
| `INK2_PROF` | unset | Print per-phase prefill & decode timing breakdown (`res`, `lgate`, `aproj`, `sdpa`, `conv`, `moer`, `moee`, `head`) to stderr. |
| `INK2_NOCUDA` | unset | Disable the `CUDA=1` GPU backend at runtime (force CPU-only). |
| `INK2_CUDA_GB` | `0` (auto) | Cap VRAM budget (GB) for `CUDA=1` loop-aware auto-placement. |
| `INK2_GPU_LAYERS` | unset (auto) | Pin an exact count `0..N` of expert layers on GPU (ranked by `passes / bytes`; `0` = dense+SDPA+head on GPU, all MoE on CPU). |
| `INK2_NOGRAPH` | unset (graph on) | Disable full-GPU CUDA Graph capture/replay (`S=1` and batched `B >= 2`). |
| `INK2_CUDA_TEST` | unset | Run the standalone GPU kernel self-test (BF16/Q8_0 GEMV/TC, all 5 `moe_group_tc` formats, and WMMA/GQA SDPA) and exit. |
| `INK2_BATCH_TEST` | unset | Validate `forward_batch()` (`B=3`, ragged positions `{5, 9, 13}`, 8 steps) against serial `forward()` and exit. |
| `INK2_BATCH_BENCH` | unset | Benchmark `forward_batch()` at batch size `B` (`1..16`, with 1 warmup step for CUDA Graph capture) for `-n N` decode steps. |
| `INK2_ORACLE_GPU` | unset | Run `run_oracle()` on the CUDA backend instead of CPU (pair with `INK2_F32_ACT=1 INK2_F32_KV=1` for strict fp32 parity). |
| `OMP_NUM_THREADS` | physical cores | Override `moe_omp_autotune()` thread count. |
| `MOE_NO_OMP_AUTOTUNE` | unset | Disable `moe_omp_autotune()` (let OpenMP default thread count stand). |

## Live benchmarks (RTX A6000 + Ryzen 9 7900)

Measured on **RTX A6000 48 GB** (`sm_86`, 768 GB/s, CUDA 12.9) + **AMD Ryzen 9 7900**
(12-core / 24-thread, AVX-512 + BF16 + VNNI, 187 GB DDR5), `make -C c inkling2 CUDA=1 ARCH=native`,
default dense Q8_0 + BF16 KV cache + CUDA Graph enabled.

### Full-GPU, loop-aware partial offload & CPU-only (1,396-token prompt, `-n 64 -t 0`)

**Native NVFP4+MXFP8 (`thinkingmachines/Inkling-2-Mini`, zero conversion):**

| Mode / Knob | VRAM | GPU Expert Layers (MoE Passes) | Prefill (1,396 tok) | Decode (64 tok) | vs CPU Decode |
|---|---:|---|---:|---:|---:|
| Full GPU (`INK2_GPU_LAYERS=24`) | 16.96 GB | 24/24 (48/48, 100%) | **1,973.3 tok/s** (0.71s) | **97.48 tok/s** (0.66s) | **10.3×** |
| `INK2_CUDA_GB=14` (16 GB-class GPU) | 13.81 GB | 21/24 (45/48, 93.8%) | **1,336.8 tok/s** (1.04s) | **61.77 tok/s** (1.04s) | **6.5×** |
| Loop core only (`INK2_GPU_LAYERS=12`) | 8.17 GB | 12/24 (36/48, 75.0%) | **712.6 tok/s** (1.96s) | **41.20 tok/s** (1.55s) | **4.4×** |
| Dense only (`INK2_GPU_LAYERS=0`) | 1.29 GB | 0/24 (0/48, 0%) | **262.7 tok/s** (5.31s) | **18.49 tok/s** (3.46s) | **2.0×** |
| CPU-only (`INK2_NOCUDA=1`, 12C) | 0 GB | — (18.1 GB RSS) | 163.0 tok/s (8.57s) | **9.46 tok/s** (6.77s) | 1.0× |

**Per-row `int4` (`Inkling-2-Mini-sabrewing-int4`, fits a 16 GB GPU in full):**

| Mode / Knob | VRAM | GPU Expert Layers (MoE Passes) | Prefill (1,396 tok) | Decode (64 tok) | vs CPU Decode |
|---|---:|---|---:|---:|---:|
| Full GPU (`INK2_GPU_LAYERS=24`) | 13.69 GB | 24/24 (48/48, 100%) | **1,832.1 tok/s** (0.76s) | **101.29 tok/s** (0.63s) | **10.4×** |
| Loop core only (`INK2_GPU_LAYERS=12`) | 7.54 GB | 12/24 (36/48, 75.0%) | **920.1 tok/s** (1.52s) | **49.49 tok/s** (1.29s) | **5.1×** |
| Dense only (`INK2_GPU_LAYERS=0`) | 1.40 GB | 0/24 (0/48, 0%) | **374.4 tok/s** (3.73s) | **21.55 tok/s** (2.97s) | **2.2×** |
| CPU-only (`INK2_NOCUDA=1`, 12C) | 0 GB | — (15.0 GB RSS) | 201.3 tok/s (6.93s) | **9.74 tok/s** (6.57s) | 1.0× |

At short context (~12-token prompt, `-n 128 -t 0`), full-GPU single-stream decode reaches
**107.6 tok/s** (NVFP4+MXFP8) and **112.4 tok/s** (`int4`); at 5,642-token context,
NVFP4+MXFP8 holds **95.0 tok/s** decode and **1,862 tok/s** prefill.

### Continuous batching (`KV_SLOTS` / `INK2_BATCH_BENCH`, GPU & CPU)

Steady-state batched decode (`INK2_BATCH_BENCH=B`, 12-token prompt, 1 warmup step, `-n 64` GPU / `-n 16` CPU):

| Batch `B` | GPU NVFP4+MXFP8 (agg / stream) | GPU `int4` (agg / stream) | CPU NVFP4+MXFP8 (agg / stream) | CPU `int4` (agg / stream) |
|---:|---:|---:|---:|---:|
| 1 | **107.6** / 107.6 tok/s | **112.4** / 112.4 tok/s | **9.87** / 9.87 tok/s | **10.04** / 10.04 tok/s |
| 2 | **124.0** / 62.0 tok/s | **137.8** / 68.9 tok/s | **14.10** / 7.05 tok/s | **14.81** / 7.41 tok/s |
| 4 | **153.8** / 38.4 tok/s | **180.5** / 45.1 tok/s | **24.30** / 6.08 tok/s | **26.63** / 6.66 tok/s |
| 8 | **178.5** / 22.3 tok/s | **214.3** / 26.8 tok/s | **44.51** / 5.56 tok/s | **49.15** / 6.14 tok/s |

On CPU-only (12-core Ryzen 9 7900, 15.0 GB RSS), running 8 concurrent streams reaches
**49.15 agg tok/s** (**4.9×** single-stream) — well suited for parallel background agent
loops on ordinary 32–64 GB RAM nodes.

### CPU ISA tier comparison (`ARCH=`, pre-Q8 BF16 dense baseline, 731-tok prompt)

Prior ISA-tier sweep on the same Ryzen 9 7900 (`OMP_NUM_THREADS=12`, BF16 dense weights;
default dense Q8_0 adds +30–35% decode across all tiers, reaching **9.5–10.0 tok/s** single-stream):

| Build (`ARCH=`) | Checkpoint | Load | Prefill (731 tok) | Decode (64 tok, BF16 dense) | Peak RSS |
|---|---|---:|---:|---:|---:|
| `x86-64-v3` (AVX2+FMA) | NVFP4+MXFP8 | 10.6s | **93.8 tok/s** (7.79s) | 6.85 tok/s | 18.4 GB |
| `x86-64-v3` (AVX2+FMA) | `int4` | 5.9s | **92.6 tok/s** (7.90s) | 7.08 tok/s | 15.3 GB |
| `x86-64-v4` (AVX-512) | NVFP4+MXFP8 | 10.5s | **102.7 tok/s** (7.11s) | 7.11 tok/s | 18.4 GB |
| `x86-64-v4` (AVX-512) | `int4` | 5.8s | **104.5 tok/s** (6.99s) | 7.33 tok/s | 15.3 GB |
| `native` (AVX-512+BF16+VNNI) | NVFP4+MXFP8 | 10.6s | **171.1 tok/s** (4.27s) | 7.16 tok/s | 18.4 GB |
| `native` (AVX-512+BF16+VNNI) | `int4` (VNNI) | 5.9s | **204.4 tok/s** (3.58s) | 7.38 tok/s | 15.3 GB |

### 256-bit AVX-VNNI prefill A/B (776-tok prompt, `-n 16 -t 0`)

Same 256-bit binary (`-march=native -DMOE_FORCE_AVX2`, default dense Q8_0 + BF16 KV), toggling
`INK2_NO_VNNI=1` (AVX2+FMA FP32) vs default 256-bit `vpdpbusd` on Ryzen 9 7900 (live-executed
via EVEX 256-bit `vpdpbusd`; identical C kernel separately compiled and disassembly-verified for
`-march=alderlake` with VEX `vpdpbusd`, `0` ZMM instructions, `0` K-loop spills):

| Checkpoint | Threads | AVX2+FMA (`INK2_NO_VNNI=1`) | 256-bit AVX-VNNI | Speedup |
|---|---:|---:|---:|---:|
| `int4` (per-row) | 6 (6 P-core proxy) | 59.2 tok/s (13.10s) | **114.7 tok/s** (6.77s) | **1.94×** |
| `int4` (per-row) | 12 | 73.3 tok/s (10.59s) | **170.3–172.2 tok/s** (4.51–4.56s) | **2.32–2.35×** |
| NVFP4+MXFP8 | 6 (6 P-core proxy) | 52.0 tok/s (14.93s) | **93.0 tok/s** (8.35s) | **1.79×** |
| NVFP4+MXFP8 | 12 | 58.3–59.1 tok/s (13.13–13.30s) | **135.3 tok/s** (5.73s) | **2.29–2.32×** |

- **Gateway & tokenizer:** verified live through `c/openai_server.py` (auto-detected
  `inkling2`, thinking off & low, `--kv-slots 4`); `c/tok.h` 23/23 tokens bit-for-bit
  identical to HF `AutoTokenizer`.

## Validation

```sh
cd c && make inkling2 ARCH=native
make kernel-check ARCH=native       # quant + VNNI + AVX2/AVX-512 tiled GEMM vs double reference
make inkling2-test ARCH=native      # needs torch + transformers from tools/oracle-inkling2-loop-requirements.txt
make inkling2-container ARCH=native # fabricated NVFP4+MXFP8 -> direct native, --xbits 0, int4, and planar int4-g64 oracles

# CUDA backend & continuous-batching validation
make inkling2 CUDA=1 ARCH=native
INK2_CUDA_TEST=1 ./inkling2         # BF16/Q8_0 GEMV/TC + all 5 moe_group_tc formats + SDPA vs double reference
INK2_ORACLE_GPU=1 INK2_F32_ACT=1 INK2_F32_KV=1 SNAP=tiny_inkling2_nvfp4 ./inkling2 tiny_inkling2_twin/ref_inkling2.json
INK2_BATCH_TEST=1 SNAP=tiny_inkling2_nvfp4 ./inkling2 # ragged B=3 batched decode vs serial forward()
```

All CPU targets are verified across `ARCH=x86-64-v3`, `ARCH=x86-64-v4`, and `ARCH=native`
(18/18 `ORACLE PASS` across the 3 tiers, plus ASan+UBSan clean). The `CUDA=1` backend passes
all 6 tiny-model `transformers` oracles (`42/42` teacher forcing, `24/24` greedy, `+0.00%`
ppl, `max|diff| ≤ 5.6e-5`), `INK2_BATCH_TEST=1` across F32/NVFP4/int4/int4-g64/partial-offload,
and `compute-sanitizer --tool memcheck` (0 errors) in full-GPU (CUDA Graph active and
`INK2_NOGRAPH=1`) and partial-offload modes on RTX A6000.

**The f32 oracles (`make inkling2-test`).** `tools/make_tiny_inkling2_loop.py` builds two tiny
fixtures directly from `transformers`' `Inkling2LoopForCausalLM` (12 layers, loop `3..9 × 3`
passes = 24 state layers, global attention at layers 5 & 11, local sliding window 8 with
short-convs elsewhere) and `Inkling2ForCausalLM` (`--no-loop`, 12 layers, `loop_p = 1`).
Both check full-prompt logits, split prefill (`10+8` tokens) against one-shot prefill, 42-step
teacher forcing, and 24-step greedy decode.

**Direct NVFP4+MXFP8 & converted containers (`make inkling2-container`).**
`tools/make_tiny_inkling2_nvfp4.py` fabricates a checkpoint shaped like
`thinkingmachines/Inkling-2-Mini`: multimodal `text_config` + `loop_config` + `local_layer_ids` +
`quantization_config`, early layers in NVFP4 (`e2m1` packed nibbles + `F8_E4M3` block-16 scales +
`_amax` + `_outer_scale_denominator`), final layers in MXFP8 (`F8_E4M3` + `U8` UE8M0 block-32
scales), interleaved `w13_weight`, and a dummy `model.visual.*` tensor. The target validates all
four paths token-exact (`42/42` teacher forcing, `24/24` greedy, `0.000e+00` split-prefill diff)
against fresh `transformers` oracles on the matching dequantized weights:
1. Direct native NVFP4+MXFP8 loading (`SNAP=tiny_inkling2_nvfp4`, zero conversion)
2. Converted f32 (`--xbits 0`)
3. Converted per-row int4 (`--xbits 4 --group 0`)
4. Converted planar int4 g64 (`--xbits 4 --group 64`, 2-way compatible with upstream `colibri`)

## Not done yet

- **Real-checkpoint perplexity delta:** Per-row int4 and planar `int4-g64` outputs are coherent
  on coding and math prompts, but perplexity vs native NVFP4/MXFP8 has not been formally
  benchmarked yet.
- **Not implemented:** vision encoder (`model.visual.*`), MTP drafter (`mtp.*`), and `response_format`
  GBNF grammar framing in serve mode.
