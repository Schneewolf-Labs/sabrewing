#!/usr/bin/env python3
"""Build a tiny random-weight Inkling-2-Mini (inkling2_loop) or plain Inkling-2 (inkling2)
text model and its transformers oracle for inkling2.c.

The reference is transformers' Inkling2LoopForCausalLM (or Inkling2ForCausalLM with --no-loop).
Saves a small snapshot (safetensors + config.json) and ref_inkling2.json with
{prompt_ids, full_ids, tf_pred, ppl_ref, prompt_last_logits}.

Usage:
  python3 make_tiny_inkling2_loop.py <outdir> [--no-loop]
"""
import json
import os
import sys

import torch

PROMPT = [7, 42, 199, 3, 88, 154, 21, 60, 9, 133, 77, 245, 17, 4, 230, 101, 66, 12]
N_NEW = 24


def compute_oracle(model, out):
    ids = torch.tensor([PROMPT], dtype=torch.long)
    with torch.no_grad():
        gen = model.generate(ids, max_new_tokens=N_NEW, do_sample=False, use_cache=True)
        full = gen[0].tolist()
        logits = model(torch.tensor([full], dtype=torch.long)).logits[0]
        tf = logits.argmax(-1).tolist()
        logp = torch.log_softmax(logits[:-1].float(), dim=-1)
        ppl = float(torch.exp(-logp.gather(1, torch.tensor(full[1:])[:, None]).mean()))
        last = model(ids).logits[0, -1].tolist()
    ref = {
        "prompt_ids": PROMPT,
        "full_ids": full,
        "tf_pred": tf,
        "ppl_ref": ppl,
        "prompt_last_logits": last,
    }
    with open(os.path.join(out, "ref_inkling2.json"), "w") as f:
        json.dump(ref, f)
    print(f"continuation: {full[len(PROMPT):]}  ppl={ppl:.4f}")


def randomize(model):
    """Draw every parameter at random (gains near 1) so no gate, query, or clip is a no-op."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 1 and ("norm" in name or name.endswith(".scale")):
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(0.2 * torch.randn(p.shape, generator=g))


def main():
    no_loop = "--no-loop" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        sys.exit(__doc__)
    out = args[0]
    os.makedirs(out, exist_ok=True)

    common = dict(
        vocab_size=256,
        unpadded_vocab_size=250,
        hidden_size=64,
        num_hidden_layers=12,           # global layers at 5 (inside loop) and 11
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=8,
        d_rel=8,
        rel_extent=32,
        log_scaling_n_floor=8,          # small, so tau != 1 is exercised
        log_scaling_alpha=0.1,
        qk_l2_clip_threshold=2.0,       # low, so the L2 clips bind
        rel_l2_clip_threshold=1.0,
        n_layers_per_attn_res_block=3,  # blocks at 0, 3, 6, 9 (two inside the loop)
        moe_intermediate_size=64,
        n_routed_experts=8,
        num_experts_per_tok=2,
        route_scale=2.0,
        mlp_gate_softcap=1.0,           # low, so SwiGLU softcaps bind
        mlp_up_softcap=2.0,
        final_logit_softcapping=5.0,
        max_position_embeddings=4096,
        eos_token_id=None,
    )

    torch.manual_seed(0)
    if no_loop:
        try:
            from transformers import Inkling2ForCausalLM, Inkling2TextConfig
        except ImportError:
            sys.exit("transformers has no Inkling-2 support: install tools/oracle-inkling2-loop-requirements.txt")
        model = Inkling2ForCausalLM(Inkling2TextConfig(**common)).eval().float()
    else:
        try:
            from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig
        except ImportError:
            sys.exit("transformers has no Inkling-2-Mini support: install tools/oracle-inkling2-loop-requirements.txt")
        model = Inkling2LoopForCausalLM(Inkling2LoopTextConfig(
            **common,
            loop_layer_index_start=3,
            loop_layer_index_end=9,
            loop_num_passes=3,
            loop_gate_rank=8,
        )).eval().float()

    randomize(model)
    model.save_pretrained(out, safe_serialization=True)
    compute_oracle(model, out)
    print(f"saved tiny model + ref_inkling2.json to {out}/")


if __name__ == "__main__":
    main()
