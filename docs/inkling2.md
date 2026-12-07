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

`c/inkling2.c`, `c/moe_matmul.h`, and `c/moe_quant.h` ship tuned kernels for three
x86-64 ISA tiers (selected with `make -C c inkling2 ARCH=...`):

| Build flag | Target CPUs | What activates |
|---|---|---|
| `ARCH=x86-64-v3` (default) | Any AVX2+FMA CPU (Haswell+, Zen 1/2/3+, portable CI/release builds) | Register-blocked `4×3` AVX2+FMA tiled GEMM, AVX2 `S=1` GEMV for all quant formats (incl. branchless 8-lane E4M3), AVX2 elementwise/SDPA/MoE |
| `ARCH=x86-64-v4` | AVX-512F/BW/DQ/VL without BF16/VNNI (Skylake-X, Ice Lake, Rocket Lake) | Register-blocked `4×4` AVX-512 F32 tiled GEMM, AVX-512 `S=1` GEMV, grouped-Q SDPA, fused attention & MoE |
| `ARCH=native` | Zen 4 / Sapphire Rapids+ (AVX-512 + `AVX512_BF16` + `AVX512_VNNI`) | All of `v4` plus `vdpbf16ps` BF16 `4×4` tiled GEMM (attention projections + NVFP4/MXFP8/g64 MoE prefill) and `vpdpbusd` (`u8 × s8`) VNNI `4×4` tiled MoE prefill on per-row `int4` |

All four hot tiled GEMM inner loops keep their 12–16 vector accumulators in scalar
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

### Serving, prefix cache & memory

- **512-token chunked prefill**: long prompts are processed in 512-token chunks so scratch
  activations stay bounded instead of growing linearly with context length.
- **Default BF16 KV cache**: halves KV cache RAM and memory bandwidth with negligible
  numerical difference (verified token-for-token identical on 1,245-tok greedy decode).
  Set `INK2_F32_KV=1` to force FP32 KV (`EXACT=1` always uses FP32 KV).
- **3-slot LRU prefix cache (`SERVE=1`)**: automatically snapshots KV + conv + AttnRes
  block state on `<|message_user|>` turn boundaries and reuses the longest matching prefix
  across multi-turn agent conversations (disable with `INK2_PREFIX_CACHE=0`).

### CUDA backend & loop-aware partial offloading (`CUDA=1`)

`c/backend_cuda_ink2.{h,cu}` is a dedicated, zero-dependency CUDA backend (pure CUDA C++
and `sm_80+` BF16 WMMA Tensor Cores via `<mma.h>`, no cuBLAS/CUTLASS) supporting all five
Inkling-2 expert formats (`F32`, `Q4`, `Q4G64`, `NVFP4`, `MXFP8`) end-to-end on GPU:

- **Full-GPU inference:** keeps all dense projections, KV cache, conv states, Block AttnRes
  buffers, loop controllers, MoE routing/experts, and `lm_head` on GPU (`17.96 GB` VRAM for
  native NVFP4+MXFP8, `14.65 GB` VRAM for `int4`).
  - **Prefill (`S > 1`):** `64×64×32` BF16 WMMA Tensor Core GEMM for dense projections and
    grouped quantized MoE experts (`BM=64`), with branchless ALU FP4/FP8 decoders and
    vectorized online-softmax SDPA.
  - **Decode (`S = 1`):** fused 6-projection attention GEMV, Split-K (`8×`) online-softmax
    SDPA with coalesced relative-bias precompute, warp-parallel top-K routing, `SHFL.IDX`
    warp-register FP4 decode, and full-pass **CUDA Graph** capture/replay (one `cudaGraphLaunch`
    per token, H2D input through D2H logits; disable with `INK2_NOGRAPH=1`).
- **Loop-aware partial layer offloading:** when VRAM is tight (or capped via `INK2_CUDA_GB=G`
  or `INK2_GPU_LAYERS=N`), `embed.weight` stays in host RAM, dense weights + KV + conv state
  stay on GPU (`~2.3 GB` VRAM), and expert layers are placed on GPU in descending
  **`passes / bytes`** order. Because the 12 looped core layers (`6..17`) execute **3× per
  token**, placing just those 12 layers (`8.5–9.2 GB` total VRAM) puts **36/48 (75%)** of all
  MoE passes on GPU; on NVFP4+MXFP8, `INK2_CUDA_GB=14` (`13.76 GB`) places all 12 loop layers
  plus all 8 NVFP4 outer layers (**44/48 = 91.7%** of MoE passes) and leaves only the 4 heavy
  `1.05 GB` MXFP8 outer layers on CPU.
- **Zero-VRAM prefix cache (`SERVE=1`):** `PCSlot` snapshots copy GPU KV/conv state to host
  RAM and restore on prefix hit, pinning `0 B` of extra VRAM between turns.

## Environment variables

Audited directly from `c/inkling2.c`, `c/backend_cuda_ink2.cu`, and `c/moe_util.h`:

| Variable | Default | Effect |
|---|---|---|
| `SNAP` | *(required)* | Model snapshot directory (native NVFP4+MXFP8 or converted container). |
| `SERVE` | unset | Run the `moe_serve.h` mux stdin/stdout serve loop (used by `openai_server.py`). |
| `EXACT` | unset | Force double-precision reference paths and FP32 KV cache (oracle mode). |
| `SEED` | clock-mixed | Explicit `uint64_t` RNG seed for reproducible sampling. |
| `INK2_F32_KV` | unset (BF16 KV) | Store KV cache in FP32 instead of BF16 (CPU and GPU). |
| `INK2_F32_ACT` | unset (BF16/VNNI/TC) | Disable BF16/VNNI/WMMA prefill activation rounding and dense Q8_0 quantization; run FP32 GEMM instead. |
| `INK2_DENSE_BF16` | unset (dense Q8_0 on) | Keep dense BF16 weights (`q/k/v/r/ag/sink/o`, loop gates, router, `lm_head`) in BF16 instead of group-32 Q8_0 (CPU and GPU). |
| `INK2_NO_VNNI` | unset (VNNI on) | Disable the AVX-512 VNNI (`vpdpbusd`) MoE prefill path on per-row `int4` (falls back to BF16/FP32). |
| `INK2_IDOT` | unset | Opt-in int8-activation dot-product path for `S=1` decode on `int4`/`int4-g64` containers. |
| `INK2_PREFIX_CACHE` | `1` (on) | Enable the 3-slot LRU serve prefix cache (`0` disables). |
| `INK2_PROF` | unset | Print per-phase prefill & decode timing breakdown (`res`, `lgate`, `aproj`, `sdpa`, `conv`, `moer`, `moee`, `head`) to stderr. |
| `INK2_NOCUDA` | unset | Disable the `CUDA=1` GPU backend at runtime (force CPU-only). |
| `INK2_CUDA_GB` | `0` (auto) | Cap VRAM budget (GB) for `CUDA=1` loop-aware auto-placement. |
| `INK2_GPU_LAYERS` | unset (auto) | Pin an exact count `0..N` of expert layers on GPU (ranked by `passes / bytes`; `0` = dense+SDPA+head on GPU, all MoE on CPU). |
| `INK2_NOGRAPH` | unset (graph on) | Disable `S=1` full-GPU CUDA Graph capture/replay. |
| `INK2_CUDA_TEST` | unset | Run the standalone GPU kernel self-test (BF16/Q8_0 GEMV/TC, all 5 `moe_group_tc` formats, and WMMA/GQA SDPA) and exit. |
| `INK2_ORACLE_GPU` | unset | Run `run_oracle()` on the CUDA backend instead of CPU (pair with `INK2_F32_ACT=1 INK2_F32_KV=1` for strict fp32 parity). |
| `OMP_NUM_THREADS` | physical cores | Override `moe_omp_autotune()` thread count. |
| `MOE_NO_OMP_AUTOTUNE` | unset | Disable `moe_omp_autotune()` (let OpenMP default thread count stand). |

## Live CPU benchmarks

Ryzen 9 7900 (12-core / 24-thread, AVX-512 + BF16 + VNNI), 187 GB DDR5, NVMe,
idle host (`load < 1.0`), `OMP_NUM_THREADS=12`, CPU-only, 731-token prompt, `-n 64 -t 0`:

| Build (`ARCH=`) | Checkpoint | Load | Prefill (731 tok) | Decode (64 tok) | Peak RSS |
|---|---|---:|---:|---:|---:|
| `x86-64-v3` (AVX2+FMA) | NVFP4+MXFP8 | 10.6s | **93.8 tok/s** (7.79s) | **6.85 tok/s** | 18.4 GB |
| `x86-64-v3` (AVX2+FMA) | `int4` | 5.9s | **92.6 tok/s** (7.90s) | **7.08 tok/s** | 15.3 GB |
| `x86-64-v4` (AVX-512) | NVFP4+MXFP8 | 10.5s | **102.7 tok/s** (7.11s) | **7.11 tok/s** | 18.4 GB |
| `x86-64-v4` (AVX-512) | `int4` | 5.8s | **104.5 tok/s** (6.99s) | **7.33 tok/s** | 15.3 GB |
| `native` (AVX-512+BF16+VNNI) | NVFP4+MXFP8 | 10.6s | **171.1 tok/s** (4.27s) | **7.16 tok/s** | 18.4 GB |
| `native` (AVX-512+BF16+VNNI) | `int4` (VNNI) | 5.9s | **204.4 tok/s** (3.58s) | **7.38 tok/s** | 15.3 GB |

- **Serve prefix cache (`SERVE=1`, `native` `int4`, 12 cores):** turn 1 cold (781 prompt
  tokens) TTFT **4.17s**; turn 2 warm (`reuse 781/842 tok`, 61 new tokens) TTFT **0.71s**
  (**5.9× faster**), decode **7.76 tok/s**, RSS **15.4 GB**.
- **Gateway & tokenizer:** verified live through `c/openai_server.py` (auto-detected
  `inkling2`, thinking off & low); `c/tok.h` 23/23 tokens bit-for-bit identical to HF
  `AutoTokenizer`.

## Live GPU & partial-offload benchmarks (RTX A6000)

RTX A6000 48 GB (`sm_86`, 768 GB/s, CUDA 12.9) + Ryzen 9 7900 (`OMP_NUM_THREADS=12`),
`make -C c inkling2 CUDA=1 ARCH=native`, 731-token prompt, `-n 64 -t 0`, default BF16 KV
and CUDA Graph enabled (full GPU):

**Native NVFP4+MXFP8 (`thinkingmachines/Inkling-2-Mini`, zero conversion):**

| Mode / Knob | VRAM | GPU Expert Layers (MoE Passes) | Prefill (731 tok) | Decode (64 tok) | vs CPU Decode |
|---|---:|---|---:|---:|---:|
| Full GPU (`INK2_GPU_LAYERS=24`) | 17.96 GB | 24/24 (48/48, 100%) | **1,453.1 tok/s** (0.50s) | **72.51 tok/s** (0.88s) | **10.2×** |
| `INK2_CUDA_GB=14` / `GPU_LAYERS=20` | 13.76 GB | 20/24 (44/48, 91.7%) | **994.6 tok/s** (0.73s) | **47.01 tok/s** (1.36s) | **6.6×** |
| `INK2_CUDA_GB=10` (12 GB-class GPU) | 9.74 GB | 13/24 (37/48, 77.1%) | **685.6 tok/s** (1.07s) | **36.76 tok/s** (1.74s) | **5.2×** |
| Loop core only (`INK2_GPU_LAYERS=12`) | 9.17 GB | 12/24 (36/48, 75.0%) | **656.5 tok/s** (1.11s) | **35.74 tok/s** (1.79s) | **5.0×** |
| Half loop (`INK2_GPU_LAYERS=6`) | 5.73 GB | 6/24 (18/48, 37.5%) | **374.7 tok/s** (1.95s) | **23.90 tok/s** (2.68s) | **3.4×** |
| Dense only (`INK2_GPU_LAYERS=0`) | 2.29 GB | 0/24 (0/48, 0%) | **262.1 tok/s** (2.79s) | **17.48 tok/s** (3.66s) | **2.5×** |
| CPU-only (`INK2_NOCUDA=1`) | 0 GB | — | 171.6 tok/s (4.26s) | 7.09 tok/s (9.03s) | 1.0× |

**Per-row `int4` (`Inkling-2-Mini-sabrewing-int4`, fits a 16 GB GPU in full):**

| Mode / Knob | VRAM | GPU Expert Layers (MoE Passes) | Prefill (731 tok) | Decode (64 tok) | vs CPU Decode |
|---|---:|---|---:|---:|---:|
| Full GPU (`INK2_GPU_LAYERS=24`) | 14.65 GB | 24/24 (48/48, 100%) | **1,586.5 tok/s** (0.46s) | **75.05 tok/s** (0.85s) | **10.2×** |
| `INK2_GPU_LAYERS=18` | 11.58 GB | 18/24 (42/48, 87.5%) | **1,098.0 tok/s** (0.67s) | **51.59 tok/s** (1.24s) | **7.0×** |
| `INK2_CUDA_GB=10` (12 GB-class GPU) | 9.53 GB | 14/24 (38/48, 79.2%) | **940.0 tok/s** (0.78s) | **43.93 tok/s** (1.46s) | **5.9×** |
| Loop core only (`INK2_GPU_LAYERS=12`) | 8.51 GB | 12/24 (36/48, 75.0%) | **873.3 tok/s** (0.84s) | **42.35 tok/s** (1.51s) | **5.7×** |
| Half loop (`INK2_GPU_LAYERS=6`) | 5.44 GB | 6/24 (18/48, 37.5%) | **538.4 tok/s** (1.36s) | **27.62 tok/s** (2.32s) | **3.7×** |
| Dense only (`INK2_GPU_LAYERS=0`) | 2.37 GB | 0/24 (0/48, 0%) | **388.0 tok/s** (1.88s) | **20.10 tok/s** (3.18s) | **2.7×** |
| CPU-only (`INK2_NOCUDA=1`) | 0 GB | — | 208.0 tok/s (3.51s) | 7.39 tok/s (8.66s) | 1.0× |

- **Serve prefix cache on GPU (`SERVE=1`, NVFP4+MXFP8, full GPU):** turn 1 cold (773 prompt
  tokens) prefill **0.79s** (TTFT 789 ms); turn 2 warm (`reuse 741/776 tok`, host-RAM KV/conv
  restore + 35 new tokens) prefill **0.20s** (TTFT **279 ms**, **2.8× faster**), decode
  **70.7 tok/s**, **0 B extra VRAM** pinned between turns.

## Validation

```sh
cd c && make inkling2 ARCH=native
make kernel-check ARCH=native       # quant + VNNI + AVX2/AVX-512 tiled GEMM vs double reference
make inkling2-test ARCH=native      # needs torch + transformers from tools/oracle-inkling2-loop-requirements.txt
make inkling2-container ARCH=native # fabricated NVFP4+MXFP8 -> direct native, --xbits 0, int4, and planar int4-g64 oracles

# CUDA backend validation (requires CUDA toolkit + GPU)
make inkling2 CUDA=1 ARCH=native
INK2_CUDA_TEST=1 ./inkling2         # BF16 GEMV/TC + all 5 moe_group_tc formats vs double reference
INK2_ORACLE_GPU=1 INK2_F32_ACT=1 INK2_F32_KV=1 SNAP=tiny_inkling2_nvfp4 ./inkling2 tiny_inkling2_twin/ref_inkling2.json
```

All CPU targets are verified across `ARCH=x86-64-v3`, `ARCH=x86-64-v4`, and `ARCH=native`
(18/18 `ORACLE PASS` across the 3 tiers, plus ASan+UBSan clean). The `CUDA=1` backend passes
all 6 tiny-model `transformers` oracles (`42/42` teacher forcing, `24/24` greedy, `+0.00%`
ppl, `max|diff| ≤ 5.6e-5`) in full-GPU (CUDA Graph active and `INK2_NOGRAPH=1`) and
partial-offload (`INK2_GPU_LAYERS=6` and `0`) modes on RTX A6000.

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
- **CPU decode optimization:** Prefill is compute-optimized across all three ISA tiers
  (93–204 tok/s on 12 cores); single-stream decode is memory-bandwidth-bound at ~7.0–7.4 tok/s
  (with `aproj` 3.9s, `moee` 2.5–3.0s, and `head` 1.4s per 64 tokens) — resident/unembed
  quantization and decode-side layout optimizations are the next lever.
- **Continuous batching (`KV_SLOTS`) on GPU:** single-stream full-GPU and partial-layer
  offload are implemented in `backend_cuda_ink2.{h,cu}`; multi-request batched decode
  (`KV_SLOTS` / `BATCH=N`) is not yet wired for `inkling2`.
- **Not implemented:** vision encoder (`model.visual.*`), MTP drafter (`mtp.*`), and `response_format`
  GBNF grammar framing in serve mode.
