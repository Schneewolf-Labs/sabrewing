#!/usr/bin/env python3
"""Convert an Inkling-2 or Inkling-2-Mini checkpoint (thinkingmachines/Inkling-2-Mini)
into a container inkling2.c reads: bf16 dense projections + f32 sensitive weights +
per-row int4 routed experts, one safetensors file per layer.

Supported expert formats under `model.llm.layers.{i}.mlp.experts.{w13_weight,w2_weight}`:
  NVFP4  <w> U8 [E, R, C/2] (e2m1, low nibble = even col), <w>_scale F8_E4M3 [E, R, C/16],
         <w>_amax F32 [E], <w>_outer_scale_denominator F32 [1].
         value = e2m1 * e4m3 * (amax[e] / denominator)
  MXFP8  <w> F8_E4M3 [E, R, C], <w>_scale U8 [E, R, C/32] (ue8m0).
         value = e4m3 * 2^(scale - 127)
  plain  <w> BF16 / F16 / F32 [E, R, C]

`w13_weight` interleaves gate and up rows (even = gate, odd = up); the container writes
gate rows then up rows as `mlp.experts.gate_up_proj` (and `mlp.experts.down_proj`),
matching `moe_quant.h`'s per-row int4 format (`--xbits 4`, default) or f32 (`--xbits 0`).
Vision (`model.visual.*`) and MTP (`mtp.*`) tensors are dropped (text-only engine).

Usage:
  python3 convert_inkling2_int4.py --indir <hf snapshot> --outdir <container> [--xbits 4|0]
  python3 convert_inkling2_int4.py --selftest
"""
import argparse
import glob
import json
import os
import re
import shutil
import time

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

P = "model.llm."

# Dense 2D projections kept as bf16; everything smaller or numerically sensitive stays f32.
BF16_RE = re.compile(
    r"(^model\.llm\.(?:embed|unembed)\.weight$"
    r"|\.attn\.(?:wq_du|wk_dv|wv_dv|wr_du|wo_ud|gate_attn)\.weight$)"
)

LAYER_RE = re.compile(r"^model\.llm\.layers\.(\d+)\.(.+)$")

FP4_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _build_e4m3_lut():
    """256-entry OCP FP8 E4M3FN lookup table as float32."""
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = sign * (mant / 8.0) * (2.0 ** -6)
        else:
            lut[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


E4M3_LUT = _build_e4m3_lut()


GS = 64
_G64_CANDS = (
    tuple((7.0, np.float32(a)) for a in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75))
    + tuple((8.0, np.float32(a)) for a in (1.0, 0.95, 0.9))
)


def quant_int4_rows(w):
    """w: f32 [O, I], I even -> (packed u8 [O, I/2], f32 scales [O]);
    low nibble = even col, high nibble = odd col, offset +8 (moe_quant.h)."""
    O, I = w.shape
    assert I % 2 == 0, f"row width {I} must be even for int4"
    s = np.abs(w).max(axis=1, keepdims=True) / 7.0
    s[s < 1e-8] = 1e-8
    q = np.clip(np.rint(w / s), -8, 7).astype(np.int32)
    lo = (q[:, 0::2] + 8).astype(np.uint8)
    hi = (q[:, 1::2] + 8).astype(np.uint8)
    return (lo | (hi << 4)), s[:, 0].astype(np.float32)


def quant_int4_g64(w):
    """w: f32 [O, I], I % 64 == 0 -> (packed u8 [O, I/2], f32 scales [O, I/64]);
    planar blocks of 64 (byte k holds elem k in low nibble, k+32 in high, as v+8),
    2-way compatible with upstream colibri's int4 g64 format."""
    O, I = w.shape
    assert I % GS == 0, f"row width {I} must be a multiple of {GS} for int4-g64"
    G = I // GS
    packed = np.empty((O, I // 2), dtype=np.uint8)
    scales = np.empty((O, G), dtype=np.float32)
    step = max(1, (1 << 16) // I)
    for r0 in range(0, O, step):
        n = min(step, O - r0)
        g = w[r0:r0 + n].reshape(n, G, GS)
        amax = np.maximum(np.abs(g).max(axis=2, keepdims=True), np.float32(1e-12))
        best_e = np.full(amax.shape, np.inf, dtype=np.float32)
        best_s = np.empty(amax.shape, dtype=np.float32)
        best_q = np.empty_like(g)
        for top, a in _G64_CANDS:
            sc = amax * (a / np.float32(top))
            q = np.clip(np.rint(g / sc), -8, 7)
            err = np.square(q * sc - g).sum(axis=2, keepdims=True)
            m = err < best_e
            np.copyto(best_e, err, where=m)
            np.copyto(best_s, sc, where=m)
            np.copyto(best_q, q, where=m)
        codes = (best_q + 8).astype(np.uint8).reshape(n, G, 2, GS // 2)
        packed[r0:r0 + n] = (codes[:, :, 0, :] | (codes[:, :, 1, :] << 4)).reshape(n, I // 2)
        scales[r0:r0 + n] = best_s.reshape(n, G)
    return packed, scales


def dequant_int4_g64(packed, scales):
    """Inverse of quant_int4_g64 -> f32 [O, I]."""
    O, half = packed.shape
    G = half // (GS // 2)
    b = packed.reshape(O, G, GS // 2)
    out = np.empty((O, G, GS), dtype=np.float32)
    out[:, :, :GS // 2] = (b & 0x0F).astype(np.float32) - 8.0
    out[:, :, GS // 2:] = (b >> 4).astype(np.float32) - 8.0
    return (out * scales[:, :, None]).reshape(O, half * 2)


def shard_index(indir):
    """Map tensor name -> shard path (works for single-file and sharded snapshots)."""
    idx_path = os.path.join(indir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        wm = json.load(open(idx_path))["weight_map"]
        return {k: os.path.join(indir, v) for k, v in wm.items()}
    out = {}
    for p in sorted(glob.glob(os.path.join(indir, "*.safetensors"))):
        with safe_open(p, framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = p
    return out


class Reader:
    """Lazy safe_open cache over shard files."""
    def __init__(self, smap):
        self.smap = smap
        self.files = {}

    def _file(self, name):
        p = self.smap[name]
        f = self.files.get(p)
        if f is None:
            f = safe_open(p, framework="pt", device="cpu")
            self.files[p] = f
        return f

    def has(self, name):
        return name in self.smap

    def tensor(self, name):
        return self._file(name).get_tensor(name)

    def raw_u8(self, name):
        """Read tensor bytes as uint8 numpy array (safe for F8_E4M3 / U8 without torch casts)."""
        t = self._file(name).get_tensor(name)
        return t.view(torch.uint8).numpy()


def decode_experts(rd, name):
    """Decode [E, R, C] routed experts (NVFP4, MXFP8, or plain float) -> f32 numpy [E, R, C]."""
    t = rd.tensor(name)
    if t.dtype == torch.uint8 and rd.has(name + "_scale") and rd.has(name + "_amax"):
        b = t.numpy()
        E, R, half_c = b.shape
        C = half_c * 2
        s = rd.raw_u8(name + "_scale").reshape(E, R, C // 16)
        amax = rd.tensor(name + "_amax").float().numpy().reshape(E, 1, 1)
        den = float(rd.tensor(name + "_outer_scale_denominator").float().reshape(-1)[0].item())
        out = np.empty((E, R, C), dtype=np.float32)
        for e in range(E):
            v = np.empty((R, C), dtype=np.float32)
            v[:, 0::2] = FP4_LUT[b[e] & 0x0F]
            v[:, 1::2] = FP4_LUT[b[e] >> 4]
            v = v.reshape(R, C // 16, 16) * E4M3_LUT[s[e]].reshape(R, C // 16, 1)
            out[e] = (v * np.float32(np.float64(amax[e, 0, 0]) / np.float64(den))).reshape(R, C)
        return out
    if t.dtype == torch.float8_e4m3fn:
        b = t.view(torch.uint8).numpy()
        E, R, C = b.shape
        s = rd.raw_u8(name + "_scale").reshape(E, R, C // 32)
        out = np.empty((E, R, C), dtype=np.float32)
        for e in range(E):
            v = E4M3_LUT[b[e]].reshape(R, C // 32, 32) * np.exp2(s[e].astype(np.float32) - 127.0).reshape(R, C // 32, 1)
            out[e] = v.reshape(R, C)
        return out
    return t.float().numpy()


def deinterleave_w13(w13):
    """[E, 2I, D] interleaved (even=gate, odd=up) -> [E, 2I, D] gate rows then up rows."""
    E, two_I, D = w13.shape
    assert two_I % 2 == 0
    I = two_I // 2
    out = np.empty_like(w13)
    out[:, :I, :] = w13[:, 0::2, :]
    out[:, I:, :] = w13[:, 1::2, :]
    return out


def convert(indir, outdir, xbits, group=64):
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    smap = shard_index(indir)
    rd = Reader(smap)

    cfg = json.load(open(os.path.join(indir, "config.json")))
    tc = cfg.get("text_config", cfg)
    n_layers = int(tc["num_hidden_layers"])

    # Partition model.llm.* tensors into misc vs per-layer; ignore model.visual.*, mtp.*,
    # and expert sidecar scale tensors.
    misc_names = []
    layer_names = [[] for _ in range(n_layers)]
    expert_sidecar = ("_scale", "_amax", "_outer_scale_denominator")
    for k in sorted(smap.keys()):
        if not k.startswith(P):
            continue
        m = LAYER_RE.match(k)
        if not m:
            misc_names.append(k)
            continue
        li = int(m.group(1))
        if li >= n_layers:
            continue
        sub = m.group(2)
        if sub.startswith("mlp.experts."):
            if sub.endswith(expert_sidecar) or sub in (
                "mlp.experts.w13_weight", "mlp.experts.w2_weight",
                "mlp.experts.gate_up_proj", "mlp.experts.down_proj",
            ):
                continue
        layer_names[li].append(k)

    # 1. Misc tensors (embed, unembed, norms, attn_res queries, cross-pass queries)
    misc_out = {}
    for k in misc_names:
        t = rd.tensor(k).float()
        misc_out[k] = t.to(torch.bfloat16) if BF16_RE.search(k) else t
    save_file(misc_out, os.path.join(outdir, "misc.safetensors"))

    # 2. Per-layer files
    total_bytes = os.path.getsize(os.path.join(outdir, "misc.safetensors"))
    for li in range(n_layers):
        lout = {}
        for k in layer_names[li]:
            t = rd.tensor(k).float()
            lout[k] = t.to(torch.bfloat16) if BF16_RE.search(k) else t

        p13 = f"{P}layers.{li}.mlp.experts.w13_weight"
        p2 = f"{P}layers.{li}.mlp.experts.w2_weight"
        pg = f"{P}layers.{li}.mlp.experts.gate_up_proj"
        pd = f"{P}layers.{li}.mlp.experts.down_proj"
        if rd.has(p13):
            w_gu = deinterleave_w13(decode_experts(rd, p13))
            w_dn = decode_experts(rd, p2)
        elif rd.has(pg):
            w_gu = rd.tensor(pg).float().numpy()
            w_dn = rd.tensor(pd).float().numpy()
        else:
            raise SystemExit(f"layer {li}: no routed experts found")

        E, two_I, D = w_gu.shape
        I = two_I // 2
        if xbits == 4 and group == 64:
            q_gu, s_gu = quant_int4_g64(w_gu.reshape(E * two_I, D))
            q_dn, s_dn = quant_int4_g64(w_dn.reshape(E * D, I))
            lout[pg] = torch.from_numpy(q_gu.reshape(E, two_I, D // 2))
            lout[pg + ".qs"] = torch.from_numpy(s_gu.reshape(E, two_I, D // GS))
            lout[pd] = torch.from_numpy(q_dn.reshape(E, D, I // 2))
            lout[pd + ".qs"] = torch.from_numpy(s_dn.reshape(E, D, I // GS))
        elif xbits == 4 and group == 0:
            q_gu, s_gu = quant_int4_rows(w_gu.reshape(E * two_I, D))
            q_dn, s_dn = quant_int4_rows(w_dn.reshape(E * D, I))
            lout[pg] = torch.from_numpy(q_gu.reshape(E, two_I, D // 2))
            lout[pg + ".qs"] = torch.from_numpy(s_gu.reshape(E, two_I))
            lout[pd] = torch.from_numpy(q_dn.reshape(E, D, I // 2))
            lout[pd + ".qs"] = torch.from_numpy(s_dn.reshape(E, D))
        elif xbits == 0:
            lout[pg] = torch.from_numpy(w_gu)
            lout[pd] = torch.from_numpy(w_dn)
        else:
            raise SystemExit(f"unsupported --xbits {xbits} --group {group} (use xbits=4 with group=64|0, or xbits=0)")

        lp = os.path.join(outdir, f"layer-{li:02d}.safetensors")
        save_file(lout, lp)
        total_bytes += os.path.getsize(lp)

    # 3. Config (strip quantization_config) + tokenizer / template sidecars
    cfg_out = json.loads(json.dumps(cfg))
    cfg_out.pop("quantization_config", None)
    if isinstance(cfg_out.get("text_config"), dict):
        cfg_out["text_config"].pop("quantization_config", None)
    with open(os.path.join(outdir, "config.json"), "w") as f:
        json.dump(cfg_out, f, indent=2)
    for fn in (
        "generation_config.json", "tokenizer.json", "tokenizer_config.json",
        "chat_template.jinja", "special_tokens_map.json",
    ):
        src = os.path.join(indir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(outdir, fn))

    print(
        f"converted {n_layers} layers (xbits={xbits}, group={group}) -> {outdir} "
        f"({total_bytes / 1e6:.2f} MB in {time.time() - t0:.2f}s)"
    )


def selftest():
    # 1. FP4 + E4M3 LUT sanity
    assert FP4_LUT[0] == 0.0 and FP4_LUT[7] == 6.0 and FP4_LUT[15] == -6.0
    assert E4M3_LUT[0x38] == 1.0 and E4M3_LUT[0xB8] == -1.0 and E4M3_LUT[0x7E] == 448.0
    assert np.isnan(E4M3_LUT[0x7F])

    # 2. w13 de-interleave
    rng = np.random.default_rng(0)
    gate = rng.standard_normal((2, 4, 8)).astype(np.float32)
    up = rng.standard_normal((2, 4, 8)).astype(np.float32)
    w13 = np.empty((2, 8, 8), dtype=np.float32)
    w13[:, 0::2, :] = gate
    w13[:, 1::2, :] = up
    gu = deinterleave_w13(w13)
    assert np.array_equal(gu[:, :4, :], gate) and np.array_equal(gu[:, 4:, :], up)

    # 3. int4 per-row + planar g64 round-trip
    w = rng.standard_normal((16, 128)).astype(np.float32)
    q, sc = quant_int4_rows(w)
    lo = (q & 0x0F).astype(np.int32) - 8
    hi = (q >> 4).astype(np.int32) - 8
    rec = np.empty_like(w)
    rec[:, 0::2] = lo
    rec[:, 1::2] = hi
    rec *= sc[:, None]
    rel_row = np.linalg.norm(rec - w) / np.linalg.norm(w)
    assert rel_row < 0.14, f"unexpected per-row int4 rel err {rel_row}"
    q64, sc64 = quant_int4_g64(w)
    rec64 = dequant_int4_g64(q64, sc64)
    rel_g64 = np.linalg.norm(rec64 - w) / np.linalg.norm(w)
    assert rel_g64 < rel_row, f"expected g64 ({rel_g64:.4f}) < per-row ({rel_row:.4f})"
    print(f"convert_inkling2_int4 selftest PASS (per-row {rel_row:.4f}, planar g64 {rel_g64:.4f})")


def main():
    ap = argparse.ArgumentParser(description="Convert Inkling-2/Inkling-2-Mini to sabrewing container")
    ap.add_argument("--indir", help="HF snapshot directory")
    ap.add_argument("--outdir", help="output container directory")
    ap.add_argument("--xbits", type=int, default=4, choices=(0, 4), help="expert bits (4=int4, 0=f32)")
    ap.add_argument("--group", type=int, default=64, choices=(0, 64), help="int4 scale group size (64=planar g64, 0=per-row)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.indir or not args.outdir:
        ap.error("--indir and --outdir are required (or pass --selftest)")
    convert(args.indir, args.outdir, args.xbits, args.group)


if __name__ == "__main__":
    main()
