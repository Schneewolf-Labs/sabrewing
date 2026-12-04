#!/usr/bin/env python3
"""Make an NVFP4 checkpoint-shaped tiny Inkling-2-Mini and its exact f32 twin.

  python3 make_tiny_inkling2_nvfp4.py <tiny_inkling2> <out_nvfp4> <out_twin> [<out_twin_i4>]

The real `thinkingmachines/Inkling-2-Mini` checkpoint stores routed experts as NVFP4
(e2m1 packed U8 + F8_E4M3 per-16-col `_scale` + F32 per-expert `_amax` + F32
`_outer_scale_denominator`) inside a multimodal `config.json` with `text_config` and
nested `loop_config`. This builds that exact shape from the tiny snapshot:

  out_nvfp4    routed experts encoded in real NVFP4; bf16-policy dense tensors pre-rounded
               to bf16; `config.json` wrapped in `text_config` + `loop_config` +
               `quantization_config` (plus a dummy `model.visual.*` tensor to prove the
               converter drops vision tensors cleanly).
  out_twin     f32, holding EXACTLY the values out_nvfp4 encodes, plus a fresh
               ref_inkling2.json computed by transformers on those weights.
  out_twin_i4  (optional) the twin with routed experts replaced by the converter's own
               `quant_int4_rows` round-trip, so the int4 container can be checked for exact
               plumbing equivalence against the f32 engine path.
"""
import json
import os
import shutil
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_inkling2_int4 import (  # noqa: E402
    BF16_RE,
    E4M3_LUT,
    FP4_LUT,
    deinterleave_w13,
    dequant_int4_g64,
    quant_int4_g64,
    quant_int4_rows,
)

# Valid E4M3FN byte encodings for positive finite values (avoid NaN 0x7F and zero 0x00)
_POS_E4M3_BYTES = np.arange(1, 0x7F, dtype=np.uint8)
_POS_E4M3_VALS = E4M3_LUT[_POS_E4M3_BYTES]
_ALL_E4M3_BYTES = np.array([b for b in range(256) if (b & 0x7F) != 0x7F], dtype=np.uint8)
_ALL_E4M3_VALS = E4M3_LUT[_ALL_E4M3_BYTES]
_ALL_E4M3_ORDER = np.argsort(_ALL_E4M3_VALS)
_SORTED_E4M3_BYTES = _ALL_E4M3_BYTES[_ALL_E4M3_ORDER]
_SORTED_E4M3_VALS = _ALL_E4M3_VALS[_ALL_E4M3_ORDER]
_FP4_MAG = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def encode_mxfp8_experts(w):
    """w: f32 numpy [E, R, C], C % 32 == 0 ->
    (w_u8 [E, R, C] as F8_E4M3 bytes, scale_u8 [E, R, C/32] ue8m0, deq f32 [E, R, C])."""
    E, R, C = w.shape
    assert C % 32 == 0, f"MXFP8 requires C % 32 == 0, got {C}"
    blocks = w.reshape(E, R, C // 32, 32)
    amax = np.abs(blocks).max(axis=-1)
    exp = np.where(amax > 0, np.ceil(np.log2(np.maximum(amax, 1e-30) / 448.0)).astype(np.int32) + 127, 127)
    exp = np.clip(exp, 1, 254).astype(np.uint8)
    bs = np.exp2(exp.astype(np.float32) - 127.0)
    scaled = blocks / bs[:, :, :, None]
    idx = np.clip(np.searchsorted(_SORTED_E4M3_VALS, scaled), 0, len(_SORTED_E4M3_VALS) - 1)
    prev = np.maximum(idx - 1, 0)
    choose_prev = np.abs(scaled - _SORTED_E4M3_VALS[prev]) < np.abs(scaled - _SORTED_E4M3_VALS[idx])
    best = np.where(choose_prev, prev, idx)
    wb = _SORTED_E4M3_BYTES[best].reshape(E, R, C)
    deq = (E4M3_LUT[wb].reshape(E, R, C // 32, 32) * bs[:, :, :, None]).reshape(E, R, C)
    return wb, exp, deq


def encode_nvfp4_experts(w):
    """w: f32 numpy [E, R, C], C % 16 == 0 ->
    (packed u8 [E, R, C/2], scale_u8 [E, R, C/16], amax f32 [E], den f32 [1], deq f32 [E, R, C])."""
    E, R, C = w.shape
    assert C % 16 == 0, f"NVFP4 requires C % 16 == 0, got {C}"
    den = np.array([448.0 * 6.0], dtype=np.float32)
    packed = np.empty((E, R, C // 2), dtype=np.uint8)
    scales = np.empty((E, R, C // 16), dtype=np.uint8)
    amax = np.empty((E,), dtype=np.float32)
    deq = np.empty((E, R, C), dtype=np.float32)
    for e in range(E):
        we = w[e]
        am = max(float(np.abs(we).max()), 1e-6)
        amax[e] = am
        outer = np.float32(np.float64(am) / np.float64(den[0]))
        blocks = we.reshape(R, C // 16, 16)
        bmax = np.abs(blocks).max(axis=2)
        target = np.maximum(bmax / (6.0 * outer), _POS_E4M3_VALS[0])
        idx = np.clip(np.searchsorted(_POS_E4M3_VALS, target, side="left"), 0, len(_POS_E4M3_BYTES) - 1)
        sb = _POS_E4M3_BYTES[idx]
        sv = E4M3_LUT[sb]
        scales[e] = sb
        scaled = blocks / (sv[:, :, None] * outer)
        sign_bit = (scaled < 0).astype(np.uint8) << 3
        mag = np.abs(scaled)
        code = np.argmin(np.abs(mag[:, :, :, None] - _FP4_MAG[None, None, None, :]), axis=-1).astype(np.uint8)
        nib = (sign_bit | code).reshape(R, C)
        packed[e] = nib[:, 0::2] | (nib[:, 1::2] << 4)
        v = np.empty((R, C), dtype=np.float32)
        v[:, 0::2] = FP4_LUT[packed[e] & 0x0F]
        v[:, 1::2] = FP4_LUT[packed[e] >> 4]
        deq[e] = (v.reshape(R, C // 16, 16) * sv[:, :, None] * outer).reshape(R, C)
    return packed, scales, amax, den, deq


def reinterleave_gu(gu):
    """[E, 2I, D] gate-then-up -> [E, 2I, D] interleaved (even=gate, odd=up)."""
    E, two_I, D = gu.shape
    I = two_I // 2
    out = np.empty_like(gu)
    out[:, 0::2, :] = gu[:, :I, :]
    out[:, 1::2, :] = gu[:, I:, :]
    return out


def wrap_real_config(flat_cfg):
    """Wrap a flat Inkling2LoopTextConfig into the real multimodal checkpoint layout."""
    tc = dict(flat_cfg)
    tc["model_type"] = "inkling2_loop_text"
    tc["intermediate_size"] = tc.pop("moe_intermediate_size", tc.get("intermediate_size"))
    ls = tc.pop("loop_layer_index_start", 0)
    le = tc.pop("loop_layer_index_end", 0)
    lp = tc.pop("loop_num_passes", 1)
    lr = tc.pop("loop_gate_rank", 0)
    if lp > 1:
        tc["loop_config"] = {
            "core_start": ls,
            "core_end": le,
            "num_passes": lp,
            "gate_rank": lr,
            "is_varloop": False,
        }
    ltypes = tc.pop("layer_types", None)
    if ltypes:
        tc["local_layer_ids"] = [i for i, t in enumerate(ltypes) if t == "hybrid_sliding"]
    return {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
        "text_config": tc,
    }


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    src, out_nvfp4, out_twin = sys.argv[1:4]
    for d in (out_nvfp4, out_twin):
        os.makedirs(d, exist_ok=True)

    sd = load_file(os.path.join(src, "model.safetensors"))
    flat_cfg = json.load(open(os.path.join(src, "config.json")))
    n_layers = int(flat_cfg["num_hidden_layers"])
    mxfp8_from = max(1, n_layers - 2)  # mirror real Inkling-2-Mini: early layers NVFP4, final layers MXFP8
    nvfp4, twin = {}, {}
    nq_fp4 = nq_fp8 = 0
    for n, t in sd.items():
        t = t.float()
        if n.endswith(".mlp.experts.w13_weight") or n.endswith(".mlp.experts.w2_weight"):
            parts = n.split(".")
            li = int(parts[parts.index("layers") + 1])
            if li >= mxfp8_from:
                wb, es, deq = encode_mxfp8_experts(t.numpy())
                nvfp4[n] = torch.from_numpy(wb).view(torch.float8_e4m3fn)
                nvfp4[n + "_scale"] = torch.from_numpy(es)
                twin[n] = torch.from_numpy(deq)
                nq_fp8 += 1
            else:
                p, sc, am, den, deq = encode_nvfp4_experts(t.numpy())
                nvfp4[n] = torch.from_numpy(p)
                nvfp4[n + "_scale"] = torch.from_numpy(sc).view(torch.float8_e4m3fn)
                nvfp4[n + "_amax"] = torch.from_numpy(am)
                nvfp4[n + "_outer_scale_denominator"] = torch.from_numpy(den)
                twin[n] = torch.from_numpy(deq)
                nq_fp4 += 1
        elif BF16_RE.search(n):
            r = t.to(torch.bfloat16)
            nvfp4[n] = r
            twin[n] = r.float()
        else:
            nvfp4[n] = twin[n] = t

    # Add a dummy vision tensor to out_nvfp4 to verify the converter drops model.visual.* cleanly.
    nvfp4["model.visual.dummy.weight"] = torch.zeros((4, 4), dtype=torch.bfloat16)

    save_file(nvfp4, os.path.join(out_nvfp4, "model.safetensors"))
    save_file(twin, os.path.join(out_twin, "model.safetensors"))

    with open(os.path.join(out_nvfp4, "config.json"), "w") as f:
        json.dump(wrap_real_config(flat_cfg), f, indent=2)
    with open(os.path.join(out_twin, "config.json"), "w") as f:
        json.dump(flat_cfg, f, indent=2)
    for fn in ("generation_config.json", "tokenizer.json"):
        p = os.path.join(src, fn)
        if os.path.exists(p):
            shutil.copy2(p, out_nvfp4)
            shutil.copy2(p, out_twin)

    # Fresh transformers oracle on the exact NVFP4-dequantized twin weights
    from transformers import Inkling2LoopForCausalLM
    ref = json.load(open(os.path.join(src, "ref_inkling2.json")))
    model = Inkling2LoopForCausalLM.from_pretrained(out_twin, dtype=torch.float32).eval()
    prompt = ref["prompt_ids"]
    n_new = len(ref["full_ids"]) - len(prompt)
    ids = torch.tensor([prompt], dtype=torch.long)
    with torch.no_grad():
        full = model.generate(ids, max_new_tokens=n_new, do_sample=False, use_cache=True)[0].tolist()
        logits = model(torch.tensor([full], dtype=torch.long)).logits[0]
        logp = torch.log_softmax(logits[:-1].float(), dim=-1)
        ppl = float(torch.exp(-logp.gather(1, torch.tensor(full[1:])[:, None]).mean()))
        last = model(ids).logits[0, -1].tolist()
    new_ref = {
        "prompt_ids": prompt,
        "full_ids": full,
        "tf_pred": logits.argmax(-1).tolist(),
        "ppl_ref": ppl,
        "prompt_last_logits": last,
    }
    for d in (out_nvfp4, out_twin):
        with open(os.path.join(d, "ref_inkling2.json"), "w") as f:
            json.dump(new_ref, f)

    if len(sys.argv) > 4:
        out_i4 = sys.argv[4]
        os.makedirs(out_i4, exist_ok=True)
        tw = dict(twin)
        for n, t in list(tw.items()):
            if n.endswith(".mlp.experts.w13_weight"):
                gu = deinterleave_w13(t.numpy())
                E, two_I, D = gu.shape
                q, sc = quant_int4_rows(gu.reshape(E * two_I, D))
                lo = (q & 0x0F).astype(np.int32) - 8
                hi = (q >> 4).astype(np.int32) - 8
                rec = np.empty((E * two_I, D), dtype=np.float32)
                rec[:, 0::2] = lo
                rec[:, 1::2] = hi
                rec *= sc[:, None]
                tw[n] = torch.from_numpy(reinterleave_gu(rec.reshape(E, two_I, D)))
            elif n.endswith(".mlp.experts.w2_weight"):
                dn = t.numpy()
                E, D, I = dn.shape
                q, sc = quant_int4_rows(dn.reshape(E * D, I))
                lo = (q & 0x0F).astype(np.int32) - 8
                hi = (q >> 4).astype(np.int32) - 8
                rec = np.empty((E * D, I), dtype=np.float32)
                rec[:, 0::2] = lo
                rec[:, 1::2] = hi
                rec *= sc[:, None]
                tw[n] = torch.from_numpy(rec.reshape(E, D, I))
        save_file(tw, os.path.join(out_i4, "model.safetensors"))
        for fn in ("config.json", "generation_config.json", "tokenizer.json"):
            p = os.path.join(out_twin, fn)
            if os.path.exists(p):
                shutil.copy2(p, out_i4)
        # Fresh transformers oracle on the int4-dequantized twin so the int4 container
        # can be verified directly for logits, split prefill, teacher forcing, and greedy tokens.
        model_i4 = Inkling2LoopForCausalLM.from_pretrained(out_i4, dtype=torch.float32).eval()
        with torch.no_grad():
            full_i4 = model_i4.generate(ids, max_new_tokens=n_new, do_sample=False, use_cache=True)[0].tolist()
            logits_i4 = model_i4(torch.tensor([full_i4], dtype=torch.long)).logits[0]
            logp_i4 = torch.log_softmax(logits_i4[:-1].float(), dim=-1)
            ppl_i4 = float(torch.exp(-logp_i4.gather(1, torch.tensor(full_i4[1:])[:, None]).mean()))
            last_i4 = model_i4(ids).logits[0, -1].tolist()
        ref_i4 = {
            "prompt_ids": prompt,
            "full_ids": full_i4,
            "tf_pred": logits_i4.argmax(-1).tolist(),
            "ppl_ref": ppl_i4,
            "prompt_last_logits": last_i4,
        }
        with open(os.path.join(out_i4, "ref_inkling2.json"), "w") as f:
            json.dump(ref_i4, f)

    if len(sys.argv) > 5:
        out_g64 = sys.argv[5]
        os.makedirs(out_g64, exist_ok=True)
        tw64 = dict(twin)
        for n, t in list(tw64.items()):
            if n.endswith(".mlp.experts.w13_weight"):
                gu = deinterleave_w13(t.numpy())
                E, two_I, D = gu.shape
                q, sc = quant_int4_g64(gu.reshape(E * two_I, D))
                rec = dequant_int4_g64(q, sc).reshape(E, two_I, D)
                tw64[n] = torch.from_numpy(reinterleave_gu(rec))
            elif n.endswith(".mlp.experts.w2_weight"):
                dn = t.numpy()
                E, D, I = dn.shape
                q, sc = quant_int4_g64(dn.reshape(E * D, I))
                tw64[n] = torch.from_numpy(dequant_int4_g64(q, sc).reshape(E, D, I))
        save_file(tw64, os.path.join(out_g64, "model.safetensors"))
        for fn in ("config.json", "generation_config.json", "tokenizer.json"):
            p = os.path.join(out_twin, fn)
            if os.path.exists(p):
                shutil.copy2(p, out_g64)
        model_g64 = Inkling2LoopForCausalLM.from_pretrained(out_g64, dtype=torch.float32).eval()
        with torch.no_grad():
            full_g64 = model_g64.generate(ids, max_new_tokens=n_new, do_sample=False, use_cache=True)[0].tolist()
            logits_g64 = model_g64(torch.tensor([full_g64], dtype=torch.long)).logits[0]
            logp_g64 = torch.log_softmax(logits_g64[:-1].float(), dim=-1)
            ppl_g64 = float(torch.exp(-logp_g64.gather(1, torch.tensor(full_g64[1:])[:, None]).mean()))
            last_g64 = model_g64(ids).logits[0, -1].tolist()
        with open(os.path.join(out_g64, "ref_inkling2.json"), "w") as f:
            json.dump({
                "prompt_ids": prompt,
                "full_ids": full_g64,
                "tf_pred": logits_g64.argmax(-1).tolist(),
                "ppl_ref": ppl_g64,
                "prompt_last_logits": last_g64,
            }, f)

    print(f"{nq_fp4} NVFP4 + {nq_fp8} MXFP8 expert tensors -> {out_nvfp4}; exact f32 twin + transformers ref -> {out_twin} (ppl {ppl:.4f})")


if __name__ == "__main__":
    main()
