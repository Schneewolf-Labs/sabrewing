#!/usr/bin/env python3
"""Convert a Qwen4-MoE BF16 checkpoint (e.g. Kintsugi-Qwen4-35B-A3B) into a sabrewing snapshot.

Handles every Qwen4-specific tensor layout:
  1. Strips `model.language_model.` -> `model.` so the container matches sabrewing's layout.
  2. Quantizes routed experts (`gate_up_proj`, `down_proj`) to per-row int4 (or --xbits 8) +
     `.qs` f32 scales. Supports both fused 3D tensors (real checkpoints) and per-expert tensors
     (tiny oracle).
  3. Keeps small, numerically load-bearing tensors in f32 (norms, router, shared_expert_gate,
     A_log, dt_bias, conv1d weights) and integer PLE hash tables in int64.
  4. Stream-merges sharded PLE `ngram_embedding.shard_0..N.weight` (~41 GB BF16 in the 35B)
     into a single contiguous `out-ple-L{li:03d}.safetensors` without loading the table into
     RAM, so qwen4.c can pread 16 rows/token (4 KB/tok) directly from the OS page cache.
  5. Copies `tokenizer-compat/tokenizer.json` (and chat_template/config) into the output root
     so qwen4's BPE tokenizer and openai_server.py work out of the box.

Usage:
  python3 tools/convert_qwen4_int4.py --indir /mnt/ZABA/Kintsugi-Qwen4-35B-A3B \
                                      --outdir /mnt/ZABA/kintsugi_qwen4_i4 [--xbits 4]
  python3 tools/convert_qwen4_int4.py --selftest
"""
import argparse
import json
import os
import re
import shutil
import struct
import time

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC_PREFIX = "model.language_model."
DST_PREFIX = "model."

F32_RE = re.compile(
    r"(norm\.weight$|norm\.bias$|norm_key\.weight$|norm_query\.weight$|norm_conv\.weight$"
    r"|layernorm\.weight$|\.mlp\.gate\.weight$|\.A_log$|\.dt_bias$"
    r"|\.conv1d\.weight$|\.conv1d\.bias$|shared_expert_gate\.weight$)"
)


def load_calib(path):
    """Load a Q4CL binary calibration file emitted by qwen4 (Q4_CAL_OUT=<path>)."""
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"Q4CL", f"bad calib magic {magic!r} in {path}"
        ver, nl, D, E, I = struct.unpack("<5I", f.read(20))
        assert ver == 1, f"unsupported calib version {ver}"
        toks, = struct.unpack("<Q", f.read(8))
        x2 = np.frombuffer(f.read(nl * D * 4), dtype=np.float32).reshape(nl, D).copy()
        h2 = np.frombuffer(f.read(nl * E * I * 4), dtype=np.float32).reshape(nl, E, I).copy()
        ecnt = np.frombuffer(f.read(nl * E * 4), dtype=np.uint32).reshape(nl, E).copy()
        ewt = np.frombuffer(f.read(nl * E * 4), dtype=np.float32).reshape(nl, E).copy()
    return {"n_layers": nl, "D": D, "E": E, "I": I, "toks": toks,
            "x2": x2, "h2": h2, "ecnt": ecnt, "ewt": ewt}


def parse_layer_spec(spec, n_layers, default_bits, default_gs):
    """Parse --layer-bits spec like '0-3:8,36-39:8' or '0-3:8:64,27:8:64,36-39:8:64'."""
    cfg = [(default_bits, default_gs) for _ in range(n_layers)]
    if not spec:
        return cfg
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        toks = part.split(":")
        assert len(toks) in (2, 3), f"bad --layer-bits entry: {part!r}"
        rng = toks[0].strip()
        bits = int(toks[1])
        gs = int(toks[2]) if len(toks) == 3 else default_gs
        assert bits in (4, 8) and gs in (0, 32, 64), f"bad bits/gs in {part!r}"
        if rng == "all":
            lo, hi = 0, n_layers - 1
        elif "-" in rng:
            a, b = rng.split("-", 1)
            lo, hi = int(a), int(b)
        else:
            lo = hi = int(rng)
        for li in range(max(0, lo), min(n_layers, hi + 1)):
            cfg[li] = (bits, gs)
    return cfg


def quant_tensor_torch(w_t, xbits, group_size=0, imp_t=None, opt_clip=False, device="cpu"):
    """Quantize a 2D [R, K] or 3D [B, O, K] weight tensor to INT4 (packed u8) or INT8 (i8).

    - group_size == 0: per-row float32 scales of shape [..., 1] -> flattened [R]
    - group_size in (32, 64): per-group bfloat16 scales of shape [R, K // group_size]
    - imp_t: optional diagonal Hessian importance weights broadcastable to w_t (e.g. [1, 1, K] or [B, 1, K])
    - opt_clip: activation-weighted (or uniform) MSE optimal scale search + 1 closed-form refinement step
    """
    dev = torch.device(device)
    w = w_t.to(device=dev, dtype=torch.float32)
    orig_shape = w.shape
    K = orig_shape[-1]
    R = int(w.numel() // K)
    w2 = w.reshape(R, K)

    gs = K if group_size == 0 else group_size
    assert K % gs == 0, f"width {K} not divisible by group_size {gs}"
    ng = K // gs
    wg = w2.reshape(R, ng, gs)

    if imp_t is not None:
        imp = imp_t.to(device=dev, dtype=torch.float32)
        if imp.ndim == 1:
            imp = imp.reshape(1, ng, gs)
        elif imp.ndim == 2:
            # [B, K] -> expand over O rows per expert
            B = imp.shape[0]
            O = R // B
            imp = imp.unsqueeze(1).expand(B, O, K).reshape(R, ng, gs)
        else:
            imp = imp.reshape(R, ng, gs)
        # Floor zero/rare channels to 1e-4 * mean so unvisited channels stay well-conditioned
        m = imp.mean(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
        imp = torch.where(m > 1e-11, imp + 1e-4 * m, torch.ones_like(imp))
    else:
        imp = None

    qmin, qmax = (-8, 7) if xbits == 4 else (-127, 127)
    s_bf16 = (group_size > 0)
    amax = wg.abs().amax(dim=-1, keepdim=True)  # [R, ng, 1]
    s_base = (amax / float(qmax)).clamp(min=1e-8)

    if opt_clip:
        if xbits == 4:
            alphas = [0.60 + 0.02 * i for i in range(21)]  # 0.60 .. 1.00
        else:
            alphas = [0.94 + 0.015 * i for i in range(5)]  # 0.94 .. 1.00 (preserve rare channels at 8-bit)
        best_s = s_base.clone()
        best_err = torch.full((R, ng, 1), float("inf"), device=dev, dtype=torch.float32)
        for a in alphas:
            sc = (s_base * a).clamp(min=1e-8)
            if s_bf16:
                sc = sc.bfloat16().float().clamp(min=1e-8)
            q = torch.clamp(torch.round(wg / sc), qmin, qmax)
            diff2 = (wg - q * sc) ** 2
            if imp is not None:
                diff2 = diff2 * imp
            err = diff2.sum(dim=-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, sc, best_s)

        # 1 step closed-form weighted least-squares scale refinement: s* = sum(c*w*q)/sum(c*q^2)
        q0 = torch.clamp(torch.round(wg / best_s), qmin, qmax)
        if imp is not None:
            num = (imp * wg * q0).sum(dim=-1, keepdim=True)
            den = (imp * q0 * q0).sum(dim=-1, keepdim=True)
        else:
            num = (wg * q0).sum(dim=-1, keepdim=True)
            den = (q0 * q0).sum(dim=-1, keepdim=True)
        s_ref = torch.where(den > 1e-12, (num / den.clamp(min=1e-12)).clamp(min=1e-8), best_s)
        if s_bf16:
            s_ref = s_ref.bfloat16().float().clamp(min=1e-8)
        q1 = torch.clamp(torch.round(wg / s_ref), qmin, qmax)
        diff2 = (wg - q1 * s_ref) ** 2
        if imp is not None:
            diff2 = diff2 * imp
        err1 = diff2.sum(dim=-1, keepdim=True)
        best_s = torch.where(err1 < best_err, s_ref, best_s)
    else:
        best_s = s_base.bfloat16().float().clamp(min=1e-8) if s_bf16 else s_base

    q = torch.clamp(torch.round(wg / best_s), qmin, qmax)
    if xbits == 4:
        q_i = q.to(torch.int16).reshape(R, K)
        lo = (q_i[:, 0::2] + 8).to(torch.uint8)
        hi = (q_i[:, 1::2] + 8).to(torch.uint8)
        q_out = (lo | (hi << 4)).contiguous().cpu()
    else:
        q_out = q.to(torch.int8).reshape(R, K).contiguous().cpu()

    if s_bf16:
        s_out = best_s.squeeze(-1).to(torch.bfloat16).contiguous().cpu()
    else:
        s_out = best_s.reshape(R).to(torch.float32).contiguous().cpu()
    return q_out, s_out


def quant_int8_rows(w):
    s = np.abs(w).max(axis=1, keepdims=True) / 127.0
    s[s < 1e-8] = 1e-8
    q = np.clip(np.rint(w / s), -128, 127).astype(np.int8)
    return q.view(np.uint8), s[:, 0].astype(np.float32)


def quant_int4_rows(w):
    O, I = w.shape
    assert I % 2 == 0, f"row width {I} must be even for int4"
    s = np.abs(w).max(axis=1, keepdims=True) / 7.0
    s[s < 1e-8] = 1e-8
    q = np.clip(np.rint(w / s), -8, 7).astype(np.int32)
    lo = (q[:, 0::2] + 8).astype(np.uint8)
    hi = (q[:, 1::2] + 8).astype(np.uint8)
    return (lo | (hi << 4)), s[:, 0].astype(np.float32)


def dst_name(n):
    return DST_PREFIX + n[len(SRC_PREFIX):] if n.startswith(SRC_PREFIX) else n


def build_shard_map(indir):
    idx = os.path.join(indir, "model.safetensors.index.json")
    if os.path.exists(idx):
        wm = json.load(open(idx))["weight_map"]
        return {n: os.path.join(indir, s) for n, s in wm.items()}
    single = os.path.join(indir, "model.safetensors")
    if os.path.exists(single):
        with safe_open(single, framework="pt") as f:
            return {n: single for n in f.keys()}
    raise SystemExit(f"no safetensors found in {indir}")


class ShardPool:
    def __init__(self, smap):
        self.smap = smap
        self.h = {}

    def _handle(self, name):
        p = self.smap.get(name)
        if p is None:
            raise KeyError(name)
        if p not in self.h:
            self.h[p] = safe_open(p, framework="pt")
        return self.h[p]

    def get(self, name):
        return self._handle(name).get_tensor(name)

    def slice(self, name):
        return self._handle(name).get_slice(name)

    def has(self, name):
        return name in self.smap

    def close(self):
        self.h.clear()


def _emit_t(out, pre_dst, gu_q, gu_s, dn_q, dn_s):
    out[f"{pre_dst}.gate_up_proj"] = gu_q.reshape(-1)
    out[f"{pre_dst}.gate_up_proj.qs"] = gu_s.contiguous()
    out[f"{pre_dst}.down_proj"] = dn_q.reshape(-1)
    out[f"{pre_dst}.down_proj.qs"] = dn_s.contiguous()


def quant_experts_fused(pool, src_pre, dst_pre, E, xbits, out,
                        group_size=0, imp_x=None, imp_h=None, opt_clip=False,
                        device="cpu", wave=32):
    gu_sl = pool.slice(f"{src_pre}.gate_up_proj")
    dn_sl = pool.slice(f"{src_pre}.down_proj")
    Eg, twoI, D = gu_sl.get_shape()
    Ed, Dd, I = dn_sl.get_shape()
    assert Eg == Ed == E, f"expert count {Eg}/{Ed} != config {E}"
    assert twoI == 2 * I and Dd == D, f"shape mismatch {gu_sl.get_shape()} vs {dn_sl.get_shape()}"
    gu_q_list, gu_s_list, dn_q_list, dn_s_list = [], [], [], []
    imp_x_t = torch.from_numpy(imp_x) if imp_x is not None else None
    for e0 in range(0, E, wave):
        e1 = min(e0 + wave, E)
        gu = gu_sl[e0:e1]
        dn = dn_sl[e0:e1]
        imp_h_t = torch.from_numpy(imp_h[e0:e1]) if imp_h is not None else None
        q, s = quant_tensor_torch(gu, xbits, group_size=group_size, imp_t=imp_x_t,
                                  opt_clip=opt_clip, device=device)
        gu_q_list.append(q); gu_s_list.append(s)
        q, s = quant_tensor_torch(dn, xbits, group_size=group_size, imp_t=imp_h_t,
                                  opt_clip=opt_clip, device=device)
        dn_q_list.append(q); dn_s_list.append(s)
    _emit_t(out, dst_pre,
            torch.cat(gu_q_list, dim=0), torch.cat(gu_s_list, dim=0),
            torch.cat(dn_q_list, dim=0), torch.cat(dn_s_list, dim=0))
    return I, D


def quant_experts_per_expert(pool, src_pre, dst_pre, E, xbits, out,
                             group_size=0, imp_x=None, imp_h=None, opt_clip=False,
                             device="cpu"):
    g0 = pool.get(f"{src_pre}.0.gate_proj.weight")
    I, D = g0.shape
    gu_q_list, gu_s_list, dn_q_list, dn_s_list = [], [], [], []
    imp_x_t = torch.from_numpy(imp_x) if imp_x is not None else None
    for e in range(E):
        g = pool.get(f"{src_pre}.{e}.gate_proj.weight")
        u = pool.get(f"{src_pre}.{e}.up_proj.weight")
        d = pool.get(f"{src_pre}.{e}.down_proj.weight")
        gu = torch.cat([g, u], dim=0)
        imp_h_t = torch.from_numpy(imp_h[e]) if imp_h is not None else None
        q, s = quant_tensor_torch(gu, xbits, group_size=group_size, imp_t=imp_x_t,
                                  opt_clip=opt_clip, device=device)
        gu_q_list.append(q); gu_s_list.append(s)
        q, s = quant_tensor_torch(d, xbits, group_size=group_size, imp_t=imp_h_t,
                                  opt_clip=opt_clip, device=device)
        dn_q_list.append(q); dn_s_list.append(s)
    _emit_t(out, dst_pre,
            torch.cat(gu_q_list, dim=0), torch.cat(gu_s_list, dim=0),
            torch.cat(dn_q_list, dim=0), torch.cat(dn_s_list, dim=0))
    return I, D


def copy_plain(pool, out, names):
    for n in names:
        if not pool.has(n):
            continue
        t = pool.get(n)
        if n.endswith(".conv1d.weight") and t.dim() == 3:
            t = t.squeeze(1)
        if t.dtype in (torch.int64, torch.int32):
            out[dst_name(n)] = t
        else:
            out[dst_name(n)] = t.float() if F32_RE.search(n) else t


def stream_merge_ple_table(smap, shard_names, dst_tensor_name, out_path):
    """Stream-concatenate sharded PLE ngram_embedding tensors into one safetensors file
    using raw file I/O (peak RAM ~64 MB even for the 41 GB 35B table)."""
    # Read safetensors headers of source shards to get dtype, shapes, and byte ranges
    header_cache = {}

    def get_meta(path, tname):
        if path not in header_cache:
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
                header_cache[path] = (8 + hlen, hdr)
        data_base, hdr = header_cache[path]
        info = hdr[tname]
        b0, b1 = info["data_offsets"]
        return info["dtype"], info["shape"], data_base + b0, b1 - b0

    total_rows = 0
    head_dim = None
    dtype_str = None
    total_bytes = 0
    spans = []
    for tname in shard_names:
        p = smap[tname]
        dt, shp, off, nbytes = get_meta(p, tname)
        assert len(shp) == 2, f"unexpected PLE shard shape {shp}"
        if dtype_str is None:
            dtype_str = dt
            head_dim = shp[1]
        else:
            assert dt == dtype_str and shp[1] == head_dim
        total_rows += shp[0]
        total_bytes += nbytes
        spans.append((p, off, nbytes))

    out_hdr = {
        dst_tensor_name: {
            "dtype": dtype_str,
            "shape": [total_rows, head_dim],
            "data_offsets": [0, total_bytes],
        }
    }
    hdr_bytes = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment
    pad = (-len(hdr_bytes)) % 8
    hdr_bytes += b" " * pad

    tmp_path = out_path + ".tmp"
    t0 = time.time()
    buf_size = 64 * 1024 * 1024
    with open(tmp_path, "wb") as out_f:
        out_f.write(struct.pack("<Q", len(hdr_bytes)))
        out_f.write(hdr_bytes)
        cur_path = None
        cur_f = None
        try:
            for p, off, nbytes in spans:
                if p != cur_path:
                    if cur_f is not None:
                        cur_f.close()
                    cur_f = open(p, "rb")
                    cur_path = p
                cur_f.seek(off)
                rem = nbytes
                while rem > 0:
                    chunk = cur_f.read(min(rem, buf_size))
                    if not chunk:
                        raise IOError(f"short read on {p}")
                    out_f.write(chunk)
                    rem -= len(chunk)
        finally:
            if cur_f is not None:
                cur_f.close()
    os.replace(tmp_path, out_path)
    dt_s = time.time() - t0
    print(f"  wrote {os.path.basename(out_path)} ({total_rows}x{head_dim} {dtype_str}, "
          f"{total_bytes / 1e9:.2f} GB from {len(shard_names)} shards in {dt_s:.1f}s)", flush=True)


def layer_tensor_names(pre, kind, has_ple):
    common = [
        f"{pre}.attn_hyper_connection.hc_norm.weight",
        f"{pre}.attn_hyper_connection.input_mix_weight_down.weight",
        f"{pre}.attn_hyper_connection.input_mix_weight_up.weight",
        f"{pre}.attn_hyper_connection.block_inject_weight.weight",
        f"{pre}.mlp_hyper_connection.hc_norm.weight",
        f"{pre}.mlp_hyper_connection.input_mix_weight_down.weight",
        f"{pre}.mlp_hyper_connection.input_mix_weight_up.weight",
        f"{pre}.mlp_hyper_connection.block_inject_weight.weight",
        f"{pre}.mlp.gate.weight",
        f"{pre}.mlp.shared_expert_gate.weight",
        f"{pre}.mlp.shared_expert.gate_proj.weight",
        f"{pre}.mlp.shared_expert.up_proj.weight",
        f"{pre}.mlp.shared_expert.down_proj.weight",
    ]
    if has_ple:
        common += [
            f"{pre}.ple.key_proj.weight",
            f"{pre}.ple.value_proj.weight",
            f"{pre}.ple.norm_key.weight",
            f"{pre}.ple.norm_query.weight",
            f"{pre}.ple.norm_conv.weight",
            f"{pre}.ple.conv1d.weight",
            f"{pre}.ple.ple_embedding.layer_multipliers",
            f"{pre}.ple.ple_embedding.ngram_heads_vocab_sizes",
            f"{pre}.ple.ple_embedding.ngram_heads_offsets",
        ]
    if kind == "linear_attention":
        return common + [f"{pre}.linear_attn.{s}" for s in (
            "in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight",
            "conv1d.weight", "conv1d.bias", "dt_bias", "A_log", "norm.weight", "out_proj.weight"
        )]
    return common + [f"{pre}.self_attn.{s}" for s in (
        "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
        "q_norm.weight", "k_norm.weight",
        "indexer.index_qk_proj.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight",
    )]


def convert(indir, outdir, xbits, group_size=0, calib_path=None, opt_clip=False,
            layer_bits="", link_ple=None, device="auto"):
    os.makedirs(outdir, exist_ok=True)
    cfg = json.load(open(os.path.join(indir, "config.json")))
    tc = cfg.get("text_config", cfg)
    n_layers = tc["num_hidden_layers"]
    E = tc["num_experts"]
    layer_types = tc.get("layer_types")
    if not layer_types:
        iv = tc.get("full_attention_interval", 4)
        layer_types = ["full_attention" if (i + 1) % iv == 0 else "linear_attention"
                       for i in range(n_layers)]
    ple_layers = {x - 1 for x in (tc.get("ple_layer_ids") or [])}

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    cal = load_calib(calib_path) if calib_path else None
    if cal is not None:
        assert cal["n_layers"] == n_layers and cal["E"] == E and cal["D"] == tc["hidden_size"], (
            f"calib shape mismatch: {cal['n_layers']}/{cal['E']}/{cal['D']}"
        )
        opt_clip = True
    lcfg = parse_layer_spec(layer_bits, n_layers, xbits, group_size)

    smap = build_shard_map(indir)
    src_pre_root = SRC_PREFIX if f"{SRC_PREFIX}embed_tokens.weight" in smap else DST_PREFIX

    n_lin = sum(t == "linear_attention" for t in layer_types)
    n_q8 = sum(b == 8 for b, _ in lcfg)
    print(f"Qwen4 convert: {n_layers} layers ({n_lin} linear, {n_layers - n_lin} full, "
          f"PLE={sorted(ple_layers)}), E={E} top-{tc['num_experts_per_tok']}, "
          f"D={tc['hidden_size']}, default=int{xbits}-g{group_size}, q8_layers={n_q8}, "
          f"opt_clip={opt_clip}, calib={cal['toks'] if cal else 0} toks, device={device}", flush=True)

    # 1. Top tensors
    top_path = os.path.join(outdir, "out-top.safetensors")
    if not os.path.exists(top_path):
        pool = ShardPool(smap)
        out = {}
        top_names = [
            f"{src_pre_root}embed_tokens.weight",
            "lm_head.weight",
            f"{src_pre_root}hyper_connection_mixer.hc_norm.weight",
            f"{src_pre_root}hyper_connection_mixer.input_mix_weight_down.weight",
            f"{src_pre_root}hyper_connection_mixer.input_mix_weight_up.weight",
        ]
        copy_plain(pool, out, top_names)
        pool.close()
        save_file(out, top_path + ".tmp")
        os.replace(top_path + ".tmp", top_path)
        print(f"  wrote out-top.safetensors ({len(out)} tensors)", flush=True)

    # 2. Layers
    t_start = time.time()
    for li in range(n_layers):
        lpath = os.path.join(outdir, f"out-layer-{li:03d}.safetensors")
        if os.path.exists(lpath):
            continue
        t0 = time.time()
        pool = ShardPool(smap)
        out = {}
        pre = f"{src_pre_root}layers.{li}"
        dpre = f"{DST_PREFIX}layers.{li}"
        l_bits, l_gs = lcfg[li]
        imp_x = cal["x2"][li] if cal is not None else None
        imp_h = cal["h2"][li] if cal is not None else None
        copy_plain(pool, out, layer_tensor_names(pre, layer_types[li], li in ple_layers))
        if pool.has(f"{pre}.mlp.experts.gate_up_proj"):
            quant_experts_fused(pool, f"{pre}.mlp.experts", f"{dpre}.mlp.experts", E, l_bits, out,
                                group_size=l_gs, imp_x=imp_x, imp_h=imp_h,
                                opt_clip=opt_clip, device=device)
        else:
            quant_experts_per_expert(pool, f"{pre}.mlp.experts", f"{dpre}.mlp.experts", E, l_bits, out,
                                     group_size=l_gs, imp_x=imp_x, imp_h=imp_h,
                                     opt_clip=opt_clip, device=device)
        pool.close()
        save_file(out, lpath + ".tmp")
        os.replace(lpath + ".tmp", lpath)
        print(f"  layer {li:02d}/{n_layers} ({layer_types[li][:4]}, int{l_bits}-g{l_gs}) -> "
              f"{os.path.basename(lpath)} ({os.path.getsize(lpath) / 1e6:.1f} MB, {time.time() - t0:.1f}s)",
              flush=True)

    # 3. PLE ngram_embedding tables (symlink if --link-ple, else stream-merge)
    for li in sorted(ple_layers):
        ppath = os.path.join(outdir, f"out-ple-L{li:03d}.safetensors")
        if os.path.exists(ppath) or os.path.islink(ppath):
            continue
        if link_ple and len(ple_layers) == 1:
            src_ple = os.path.abspath(link_ple)
            assert os.path.exists(src_ple), f"--link-ple target not found: {src_ple}"
            os.symlink(src_ple, ppath)
            print(f"  linked {os.path.basename(ppath)} -> {src_ple}", flush=True)
            continue
        pre = f"{src_pre_root}layers.{li}.ple.ple_embedding.ngram_embedding"
        dst_t = f"{DST_PREFIX}layers.{li}.ple.ple_embedding.ngram_embedding.weight"
        if f"{pre}.weight" in smap:
            shard_names = [f"{pre}.weight"]
        else:
            shard_names = []
            s = 0
            while f"{pre}.shard_{s}.weight" in smap:
                shard_names.append(f"{pre}.shard_{s}.weight")
                s += 1
        assert shard_names, f"missing PLE ngram_embedding shards for layer {li}"
        stream_merge_ple_table(smap, shard_names, dst_t, ppath)

    # 4. Copy config & tokenizer files (prefer tokenizer-compat/ for BPE tokenizer.json)
    for fn in ("config.json", "generation_config.json"):
        src = os.path.join(indir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(outdir, fn))
    compat_dir = os.path.join(indir, "tokenizer-compat")
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        csrc = os.path.join(compat_dir, fn)
        rsrc = os.path.join(indir, fn)
        src = csrc if os.path.exists(csrc) else (rsrc if os.path.exists(rsrc) else None)
        if src:
            shutil.copy2(src, os.path.join(outdir, fn))

    total_gb = sum(
        os.path.getsize(os.path.join(outdir, f))
        for f in os.listdir(outdir)
        if f.endswith(".safetensors")
    ) / 1e9
    print(f"Done in {time.time() - t_start:.1f}s. Total safetensors: {total_gb:.2f} GB in {outdir}",
          flush=True)


def selftest():
    rng = np.random.default_rng(0)
    w = rng.standard_normal((16, 128)).astype(np.float32) * 0.2
    # 1. Per-row INT4
    q, s = quant_int4_rows(w)
    lo = (q & 0x0F).astype(np.int32) - 8
    hi = (q >> 4).astype(np.int32) - 8
    deq = np.empty_like(w)
    deq[:, 0::2] = lo * s[:, None]
    deq[:, 1::2] = hi * s[:, None]
    err = np.abs(w - deq).max()
    assert err < 0.08, f"int4 roundtrip error too high: {err}"

    # 2. Grouped INT4 (g32, BF16 scales) + activation-weighted MSE beats uniform RTN on outlier channels
    imp = np.ones(128, dtype=np.float32)
    imp[:16] = 100.0
    wt = torch.from_numpy(w)
    impt = torch.from_numpy(imp)
    q_rtn, s_rtn = quant_tensor_torch(wt, 4, group_size=32, opt_clip=False)
    q_opt, s_opt = quant_tensor_torch(wt, 4, group_size=32, imp_t=impt, opt_clip=True)
    def deq_g4(qt, st, gs=32):
        qn = qt.numpy()
        sn = st.float().numpy()
        out = np.empty((qn.shape[0], qn.shape[1] * 2), np.float32)
        out[:, 0::2] = (qn & 0x0F).astype(np.int32) - 8
        out[:, 1::2] = (qn >> 4).astype(np.int32) - 8
        return (out.reshape(qn.shape[0], -1, gs) * sn[:, :, None]).reshape(qn.shape[0], -1)
    mse_rtn = (((w - deq_g4(q_rtn, s_rtn)) ** 2) * imp[None, :]).mean()
    mse_opt = (((w - deq_g4(q_opt, s_opt)) ** 2) * imp[None, :]).mean()
    assert mse_opt <= mse_rtn, f"opt_clip MSE {mse_opt} > RTN {mse_rtn}"

    # 3. Grouped INT8 (g64, BF16 scales): RTN max error + weighted MSE improvement
    q8r, s8r = quant_tensor_torch(wt, 8, group_size=64, opt_clip=False)
    deq8r = (q8r.float().reshape(16, 2, 64) * s8r.float().unsqueeze(-1)).reshape(16, 128).numpy()
    err8 = np.abs(w - deq8r).max()
    assert err8 < 0.006, f"int8-g64 RTN error too high: {err8}"
    q8o, s8o = quant_tensor_torch(wt, 8, group_size=64, imp_t=impt, opt_clip=True)
    deq8o = (q8o.float().reshape(16, 2, 64) * s8o.float().unsqueeze(-1)).reshape(16, 128).numpy()
    wmse8r = (((w - deq8r) ** 2) * imp[None, :]).mean()
    wmse8o = (((w - deq8o) ** 2) * imp[None, :]).mean()
    assert wmse8o <= wmse8r, f"int8-g64 opt wmse {wmse8o} > rtn {wmse8r}"
    print(f"selftest PASS (row4 max={err:.4f}, g32 wmse {mse_rtn:.6f}->{mse_opt:.6f}, i8g64 max={err8:.5f} wmse {wmse8r:.2e}->{wmse8o:.2e})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir")
    ap.add_argument("--outdir")
    ap.add_argument("--xbits", type=int, default=4, choices=(4, 8))
    ap.add_argument("--group-size", type=int, default=0, choices=(0, 32, 64))
    ap.add_argument("--calib", default=None, help="Q4CL calibration file from Q4_CAL_OUT")
    ap.add_argument("--opt-clip", action="store_true", help="MSE-optimal scale clipping + refinement")
    ap.add_argument("--layer-bits", default="", help="Per-layer override, e.g. '0-3:8:64,36-39:8:64'")
    ap.add_argument("--link-ple", default=None, help="Symlink existing out-ple-L001.safetensors instead of copying")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    else:
        assert args.indir and args.outdir, "--indir and --outdir required"
        convert(args.indir, args.outdir, args.xbits,
                group_size=args.group_size, calib_path=args.calib,
                opt_clip=args.opt_clip, layer_bits=args.layer_bits,
                link_ple=args.link_ple, device=args.device)
