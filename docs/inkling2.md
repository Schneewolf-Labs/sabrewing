# Inkling-2-Mini on sabrewing

[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is a looped
mixture-of-experts model (`inkling2_loop`, natively multimodal — text-only here, vision tower
and MTP dropped on conversion): **25.8B text parameters** across 24 unique transformer layers
executed as **48 effective layers** via a 3-pass loop over layers `6..18`, `H = 2304`,
128 routed experts (`top-8`, `I = 1152`, no shared expert, ~2.0B unique / ~4.0B effective active
parameters excl. embeddings), vocab 200,058 (`unembed.weight` padded to 201,024).
Engine: `c/inkling2.c`. It also runs plain non-looped `inkling2` (`loop_p = 1`).
Reference: HuggingFace `transformers` PR #51050 (`Inkling2LoopForCausalLM` / `Inkling2ForCausalLM`),
against which both variants are validated token-exact on tiny fixtures.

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

## Validation

```sh
cd c && make inkling2 ARCH=native
make inkling2-test       # needs torch + transformers from tools/oracle-inkling2-loop-requirements.txt
make inkling2-container  # fabricated NVFP4+MXFP8 checkpoint -> direct native, --xbits 0, per-row int4, and planar int4-g64 oracles
```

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

## Running the real checkpoint

**Direct native NVFP4+MXFP8 (recommended — zero conversion, zero re-quantization loss):**

```sh
hf download thinkingmachines/Inkling-2-Mini --local-dir ~/models/Inkling-2-Mini
cd c && make inkling2 ARCH=native        # CUDA=1 puts bf16 residents in VRAM
SNAP=~/models/Inkling-2-Mini ./inkling2 -f chat.txt -n 128
python3 openai_server.py --engine ./inkling2 --model ~/models/Inkling-2-Mini
```

**Or use / convert to an int4 container** (planar `int4-g64` default — 2-way compatible with
upstream `colibri` — or legacy per-row `--group 0`; pre-converted per-row int4 is also on the Hub at
[`sabrewing-engine/Inkling-2-Mini-sabrewing-int4`](https://huggingface.co/sabrewing-engine/Inkling-2-Mini-sabrewing-int4),
15.2 GiB):

```sh
python3 c/tools/convert_inkling2_int4.py \
    --indir ~/models/Inkling-2-Mini \
    --outdir ~/models/inkling2_mini_g64          # --group 64 (default) or --group 0
```

`inkling2.c` auto-detects the expert format per layer (`XF_NVFP4`, `XF_MXFP8`, `XF_Q4G64` via 3D
`.qs`, `XF_Q4` via 2D `.qs`, or `XF_F32`). Set `INK2_IDOT=1` to use the int8-activation VNNI path
on `int4`/`int4-g64` containers.

**Live CPU baseline (Ryzen 9 7900, 12-core AVX-512, NVMe, `ARCH=native`, CPU-only):**
- **Direct native NVFP4+MXFP8 (`/mnt/ZABA/Inkling-2-Mini`):** 9.9s load, 18.0 GB RSS, 28.6 tok/s prefill (56 tok), 5.57 tok/s decode (96 tok)
- **Converted per-row int4 (15.2 GiB):** 6.7–6.9s load, 14.8 GB RSS, 20.7 tok/s prefill, 5.33–5.37 tok/s decode
- **Gateway & tokenizer:** verified live through `c/openai_server.py` (auto-detected `inkling2`, thinking off & low); `c/tok.h` 23/23 tokens bit-for-bit identical to HF `AutoTokenizer`

## Not done yet

- **Real-checkpoint perplexity delta:** Per-row int4 output is coherent on coding and math prompts,
  but perplexity vs native NVFP4/MXFP8 has not been formally benchmarked yet.
- **CUDA expert tier & batching:** `CUDA=1` moves bf16 residents to VRAM via
  `backend_cuda_laguna.h` (verified on the tiny fixture on RTX A6000), but there is no GPU expert
  cache or continuous batching (`KV_SLOTS`) yet.
- **Not implemented:** vision encoder (`model.visual.*`), MTP drafter (`mtp.*`), and `response_format`
  GBNF grammar framing in serve mode.
