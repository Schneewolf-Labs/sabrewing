# Inkling-2-Mini on sabrewing

[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is a looped
mixture-of-experts model (`inkling2_loop`, natively multimodal — text-only here, vision tower
dropped on conversion): 28 unique transformer layers executed as 68 effective layers via a
3-pass loop over layers 4..23, 256 routed experts (top-8, sigmoid router with
`routed_scaling_factor = 1.0`) + shared expert, vocab 200,058 (unembed padded to 201,024).
Engine: `c/inkling2.c`. It also runs plain non-looped `inkling2` (`loop_p = 1`).
Reference: HuggingFace `transformers` PR #51050 (`Inkling2LoopForCausalLM` / `Inkling2ForCausalLM`),
against which both variants are validated token-exact on tiny fixtures.

## What is in a layer

| Component | Inkling-2-Mini | Notes |
|---|---|---|
| Loop schedule | Prefix `0..start-1`, loop `start..end-1` × `p` passes, suffix `end..L-1` | Shared weights across loop passes, **separate KV and conv state per state layer** (`num_state_layers = L + (p - 1) * (end - start)`) |
| Loop pass conditioning | Per-pass learned `step_embeddings[pass]` added to residual before each looped layer (`step_embedding_strategy = "add"`) | Optional per-pass `loop_gate` (`sigmoid(h · gate)`) supported when present |
| Attention | Hybrid local + global GQA with learned attention sinks (`sinks[h]`) and output gate (`q_proj` doubles Q with `q_gate = sigmoid(...)`) | Local layers: depthwise causal short-conv (`conv_q/k/v`, width 4) + sliding window + RoPE (`local_rope_theta`); Global layers: full causal + RoPE (`global_rope_theta`) |
| Norms | RMSNorm with **additive `+1` weights** (`w_eff = 1 + w`, `eps = 1e-6`), pre- and post-norm around both attention and MLP | QK-norm per head, applied before short-conv on local layers |
| MoE | Sigmoid router + `routing_bias` (selection only, renormalized unbiased weights), `num_experts` routed + shared MLP (`dense_mlp`) | Clamped SwiGLU on routed experts (`gate <= 7.0`, `|up| <= 7.0`); `w13_weight` interleaved `[gate_0, up_0, gate_1, up_1, ...]` in checkpoint, de-interleaved at load/conversion |
| Logits | `unembed.weight` padded to `vocab_size` (201,024), sliced to `unpadded_vocab_size` (200,058) | Optional `final_logit_softcapping` applied when configured |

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

```sh
hf download thinkingmachines/Inkling-2-Mini --local-dir ~/models/inkling2_mini_nvfp4
python3 c/tools/convert_inkling2_int4.py \
    --indir ~/models/inkling2_mini_nvfp4 \
    --outdir ~/models/inkling2_mini_i4
cd c && make inkling2 ARCH=native        # CUDA=1 puts bf16 residents in VRAM
SNAP=~/models/inkling2_mini_i4 ./inkling2 -p "Hello" -n 128
python3 openai_server.py --engine ./inkling2 --model ~/models/inkling2_mini_i4
```

`convert_inkling2_int4.py` decodes the checkpoint's NVFP4 routed experts (and supports MXFP8 or
plain float sources), de-interleaves `w13_weight` into `[gate; up]`, quantizes routed experts to
per-row int4 (`--xbits 4`, or lossless f32 with `--xbits 0`), stores dense attention/shared
projections in bf16 and small sensitive weights (norms, routers, convs, step embeddings, sinks)
in f32, drops `model.visual.*` and `mtp.*`, and strips `quantization_config` from the output
`config.json`.

## Not done yet

All validation above is on tiny `transformers` and fabricated-NVFP4 fixtures; the real
`thinkingmachines/Inkling-2-Mini` checkpoint has not been downloaded or benchmarked yet.

- **Real-checkpoint perplexity & speed:** Measure int4 perplexity loss vs NVFP4 and token/s on the
  real 127B checkpoint before trusting quantization quality or tuning threads.
- **CUDA expert tier & batching:** `CUDA=1` moves bf16 residents to VRAM via
  `backend_cuda_laguna.h`, but there is no GPU expert cache or continuous batching (`KV_SLOTS`)
  yet.
- **Not implemented:** vision encoder (`model.visual.*`), MTP drafter (`mtp.*`), and `response_format`
  GBNF grammar framing in serve mode.
