#!/usr/bin/env python3
"""Build a tiny random-weight Qwen4-MoE text model + oracle fixture for qwen4.c.

Exercises every architectural branch of Qwen4-35B-A3B:
- Hyper-connections (hc_count=4, hc_lowrank=16): 4 residual streams with grouped RMSNorm,
  low-rank input mixing, per-stream block injection, and final hyper_connection_mixer.
- PLE (ple_layer_ids=[2] -> layer 1): hashed 2-gram & 3-gram embedding lookup with EOS
  boundary reset, key/query/conv grouped RMSNorm, signed-sqrt gating, dilated depthwise
  conv1d (kernel=4, dilation=3).
- 3:1 linear_attention / full_attention interleave.
- Gated DeltaNet linear attention with output_gate_type="sigmoid" (RMSNormGated uses
  sigmoid instead of Qwen3.5's silu).
- Full attention with QSA sparse indexer (indexer_budget=8, compress_ratio=2 so the
  36-token sequence actually exercises compressed group pooling, top-k group selection,
  and unfinished tail inclusion), partial RoPE, QK-RMSNorm, and per-element output gate.
- Softmax -> top-k -> renormalize MoE + sigmoid-gated shared expert.

Usage: /tmp/venv-qwen4/bin/python tools/make_tiny_qwen4.py <outdir>
"""
import json
import sys

import torch

try:
    from transformers import Qwen4MoeForCausalLM
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
except ImportError:
    sys.exit("transformers has no Qwen4-MoE support: install transformers>=5.26")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "tiny_qwen4"
    torch.manual_seed(0)

    layer_types = [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ] * 2

    cfg = Qwen4MoeTextConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=8,
        layer_types=layer_types,
        # Hyper-connections
        hc_count=4,
        hc_lowrank=16,
        # PLE on 1-indexed layer 2 (layer_idx == 1)
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=4,
        seed=1234,
        # Full attention + QSA sparse indexer (budget=8 so 36-tok run exercises sparsity)
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=2,
        # Gated DeltaNet linear attention
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        output_gate_type="sigmoid",
        # MoE
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        norm_topk_prob=True,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [3, 3, 2],
            "mrope_interleaved": True,
        },
        eos_token_id=255,
    )

    model = Qwen4MoeForCausalLM(cfg).eval().float()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("A_log", "dt_bias")) or p.numel() == 0:
                continue
            p.copy_(torch.randn_like(p) * 0.12)

    # Include an eos_token_id (255) inside the prompt to exercise PLE's EOS segment reset!
    prompt = [7, 42, 199, 255, 88, 154, 21, 60, 9, 133, 77, 245]
    ids = torch.tensor([prompt], dtype=torch.long)
    n_new = 24

    with torch.no_grad():
        gen = model.generate(
            ids, max_new_tokens=n_new, do_sample=False, use_cache=True, eos_token_id=-1
        )
        full = gen[0].tolist()
        logits = model(torch.tensor([full], dtype=torch.long)).logits[0]
        tf = logits.argmax(-1).tolist()
        logp = torch.log_softmax(logits[:-1].float(), dim=-1)
        nxt = torch.tensor(full[1:], dtype=torch.long)
        ppl = float(torch.exp(-logp.gather(1, nxt[:, None]).mean()))

    model.save_pretrained(out, safe_serialization=True)
    ref = {"prompt_ids": prompt, "full_ids": full, "tf_pred": tf, "ppl_ref": ppl}
    with open(f"{out}/ref_qwen4.json", "w") as f:
        json.dump(ref, f)
    print(f"saved tiny model + ref_qwen4.json to {out}/  (transformers ppl={ppl:.4f})")
    print("continuation:", full[len(prompt):])


if __name__ == "__main__":
    main()
