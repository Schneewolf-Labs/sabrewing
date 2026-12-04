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
make inkling2-container  # fabricated NVFP4 checkpoint -> converter -> --xbits 0 and --xbits 4 oracles
```

**The f32 oracles (`make inkling2-test`).** `tools/make_tiny_inkling2_loop.py` builds two tiny
fixtures directly from `transformers`' `Inkling2LoopForCausalLM` (12 layers, loop `3..9 × 3`
passes = 24 state layers, global attention at layers 5 & 11, local sliding window 8 with
short-convs elsewhere) and `Inkling2ForCausalLM` (`--no-loop`, 12 layers, `loop_p = 1`).
Both check full-prompt logits, split prefill (`10+8` tokens) against one-shot prefill, 42-step
teacher forcing, and 24-step greedy decode:

```
# inkling2_loop (tiny_inkling2)
logits: max|diff| 2.897e-05 (rel 7.87e-06) — ok
split prefill (10+8): max|diff| 0.000e+00 — ok
teacher forcing: 42/42   greedy: 24/24   ppl 83.8408 (ref 83.8408, -0.00%)
ORACLE PASS

# plain inkling2 (tiny_inkling2_noloop)
logits: max|diff| 4.690e-06 (rel 1.27e-06) — ok
split prefill (10+8): max|diff| 0.000e+00 — ok
teacher forcing: 42/42   greedy: 24/24   ppl 70.4954 (ref 70.4954, -0.00%)
ORACLE PASS
```

**The NVFP4 → int4 container (`make inkling2-container`).** `tools/make_tiny_inkling2_nvfp4.py`
fabricates a checkpoint shaped like `thinkingmachines/Inkling-2-Mini`: multimodal `text_config` +
`loop_config` + `local_layer_ids` + `quantization_config`, NVFP4 routed experts (`e2m1` packed
nibbles + `e4m3` block-16 scales + `_amax` + `_outer_scale_denominator`) with interleaved
`w13_weight`, and a dummy `model.visual.*` tensor to verify vision stripping. It runs
`tools/convert_inkling2_int4.py` at `--xbits 0` and `--xbits 4`, then validates each container
against a fresh `transformers` oracle computed on the exact matching dequantized weights:

```
# --xbits 0 container vs transformers oracle on exact NVFP4-dequantized twin
logits: max|diff| 2.348e-05 (rel 6.14e-06) — ok
split prefill (10+8): max|diff| 0.000e+00 — ok
teacher forcing: 42/42   greedy: 24/24   ppl 112.6276 (ref 112.6274, +0.00%)
ORACLE PASS

# --xbits 4 int4 container vs transformers oracle on int4 round-trip twin
logits: max|diff| 2.125e-05 (rel 5.91e-06) — ok
split prefill (10+8): max|diff| 0.000e+00 — ok
teacher forcing: 42/42   greedy: 24/24   ppl 72.6349 (ref 72.6348, +0.00%)
ORACLE PASS
```

## Converting & running the real checkpoint

Pre-converted int4 weights are on the Hub at
[`sabrewing-engine/Inkling-2-Mini-sabrewing-int4`](https://huggingface.co/sabrewing-engine/Inkling-2-Mini-sabrewing-int4)
(15.2 GiB):

```sh
hf download sabrewing-engine/Inkling-2-Mini-sabrewing-int4 --local-dir ~/models/inkling2_mini_i4
cd c && make inkling2 ARCH=native        # CUDA=1 puts bf16 residents in VRAM
SNAP=~/models/inkling2_mini_i4 ./inkling2 -f chat.txt -n 128
python3 openai_server.py --engine ./inkling2 --model ~/models/inkling2_mini_i4
```

Or convert from the original checkpoint yourself:

```sh
hf download thinkingmachines/Inkling-2-Mini --local-dir ~/models/inkling2_mini_nvfp4
python3 c/tools/convert_inkling2_int4.py \
    --indir ~/models/inkling2_mini_nvfp4 \
    --outdir ~/models/inkling2_mini_i4
```

`convert_inkling2_int4.py` decodes the shipped checkpoint's mixed expert formats (layers `0..19`
NVFP4 with `outer_scale_denominator = 2688.0`, layers `20..23` MXFP8 `F8_E4M3` + `U8` UE8M0
block-32 scales; plain float sources also supported), de-interleaves `w13_weight` into
`[gate; up]`, quantizes routed experts to per-row int4 (`--xbits 4`, or lossless f32 with
`--xbits 0`), stores dense attention/embed/unembed projections in bf16 and small sensitive weights
in f32, drops `model.visual.*` and `mtp.*`, and strips `quantization_config`.

**Live CPU check (Ryzen 9 7900, 12-core AVX-512, NVMe, `ARCH=native`, `--xbits 4`):**
- **Container size:** 15.2 GiB on disk (converted from the 18.2 GiB HF checkpoint in 402s)
- **Load & RSS:** 6.7–6.9s load, 14.5 GB RSS after load / 14.8 GB steady-state
- **Speed (CPU-only):** ~20.7 tok/s prefill, ~5.33–5.37 tok/s decode (`INK2_PROF=1`: attn 43%, moe 40%, res 17%, conv <1%)
- **Gateway:** verified live through `c/openai_server.py` (auto-detected `inkling2`, thinking off and thinking low with `reasoning_content` split and clean EOS stop)
- **Tokenizer:** `c/tok.h` verified 23/23 tokens bit-for-bit identical to HF `AutoTokenizer` on an Inkling-2 chat prompt

## Not done yet

- **Real-checkpoint perplexity delta:** Per-row int4 output is coherent on coding and math prompts,
  but perplexity vs native NVFP4/MXFP8 has not been formally benchmarked yet.
- **CUDA expert tier & batching:** `CUDA=1` moves bf16 residents to VRAM via
  `backend_cuda_laguna.h` (verified on the tiny fixture on RTX A6000), but there is no GPU expert
  cache or continuous batching (`KV_SLOTS`) yet.
- **Not implemented:** vision encoder (`model.visual.*`), MTP drafter (`mtp.*`), and `response_format`
  GBNF grammar framing in serve mode.
