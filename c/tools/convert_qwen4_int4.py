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


def _emit(out, pre_dst, gu_q, gu_s, dn_q, dn_s):
    out[f"{pre_dst}.gate_up_proj"] = torch.from_numpy(gu_q.reshape(-1))
    out[f"{pre_dst}.gate_up_proj.qs"] = torch.from_numpy(gu_s)
    out[f"{pre_dst}.down_proj"] = torch.from_numpy(dn_q.reshape(-1))
    out[f"{pre_dst}.down_proj.qs"] = torch.from_numpy(dn_s)


def _alloc(E, I, D, xbits):
    w = 2 if xbits == 4 else 1
    gu_q = np.empty((E * 2 * I, D // w), np.uint8)
    dn_q = np.empty((E * D, I // w), np.uint8)
    return gu_q, np.empty(E * 2 * I, np.float32), dn_q, np.empty(E * D, np.float32)


def quant_experts_fused(pool, src_pre, dst_pre, E, xbits, out, wave=16):
    gu_sl = pool.slice(f"{src_pre}.gate_up_proj")
    dn_sl = pool.slice(f"{src_pre}.down_proj")
    Eg, twoI, D = gu_sl.get_shape()
    Ed, Dd, I = dn_sl.get_shape()
    assert Eg == Ed == E, f"expert count {Eg}/{Ed} != config {E}"
    assert twoI == 2 * I and Dd == D, f"shape mismatch {gu_sl.get_shape()} vs {dn_sl.get_shape()}"
    quant = quant_int4_rows if xbits == 4 else quant_int8_rows
    gu_q, gu_s, dn_q, dn_s = _alloc(E, I, D, xbits)
    R = 2 * I
    for e0 in range(0, E, wave):
        e1 = min(e0 + wave, E)
        gu = gu_sl[e0:e1].float().numpy()
        dn = dn_sl[e0:e1].float().numpy()
        for j, e in enumerate(range(e0, e1)):
            q, s = quant(gu[j]); gu_q[e * R:(e + 1) * R] = q; gu_s[e * R:(e + 1) * R] = s
            q, s = quant(dn[j]); dn_q[e * D:(e + 1) * D] = q; dn_s[e * D:(e + 1) * D] = s
    _emit(out, dst_pre, gu_q, gu_s, dn_q, dn_s)
    return I, D


def quant_experts_per_expert(pool, src_pre, dst_pre, E, xbits, out):
    g0 = pool.get(f"{src_pre}.0.gate_proj.weight")
    I, D = g0.shape
    quant = quant_int4_rows if xbits == 4 else quant_int8_rows
    gu_q, gu_s, dn_q, dn_s = _alloc(E, I, D, xbits)
    R = 2 * I
    for e in range(E):
        g = pool.get(f"{src_pre}.{e}.gate_proj.weight").float().numpy()
        u = pool.get(f"{src_pre}.{e}.up_proj.weight").float().numpy()
        d = pool.get(f"{src_pre}.{e}.down_proj.weight").float().numpy()
        gu = np.concatenate([g, u], axis=0)
        q, s = quant(gu); gu_q[e * R:(e + 1) * R] = q; gu_s[e * R:(e + 1) * R] = s
        q, s = quant(d);  dn_q[e * D:(e + 1) * D] = q; dn_s[e * D:(e + 1) * D] = s
    _emit(out, dst_pre, gu_q, gu_s, dn_q, dn_s)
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


def convert(indir, outdir, xbits):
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

    smap = build_shard_map(indir)
    src_pre_root = SRC_PREFIX if f"{SRC_PREFIX}embed_tokens.weight" in smap else DST_PREFIX

    n_lin = sum(t == "linear_attention" for t in layer_types)
    print(f"Qwen4 convert: {n_layers} layers ({n_lin} linear, {n_layers - n_lin} full, "
          f"PLE={sorted(ple_layers)}), E={E} top-{tc['num_experts_per_tok']}, "
          f"D={tc['hidden_size']}, xbits={xbits}", flush=True)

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
        copy_plain(pool, out, layer_tensor_names(pre, layer_types[li], li in ple_layers))
        if pool.has(f"{pre}.mlp.experts.gate_up_proj"):
            quant_experts_fused(pool, f"{pre}.mlp.experts", f"{dpre}.mlp.experts", E, xbits, out)
        else:
            quant_experts_per_expert(pool, f"{pre}.mlp.experts", f"{dpre}.mlp.experts", E, xbits, out)
        pool.close()
        save_file(out, lpath + ".tmp")
        os.replace(lpath + ".tmp", lpath)
        print(f"  layer {li:02d}/{n_layers} ({layer_types[li][:4]}) -> {os.path.basename(lpath)} "
              f"({os.path.getsize(lpath) / 1e6:.1f} MB, {time.time() - t0:.1f}s)", flush=True)

    # 3. PLE ngram_embedding tables (stream-merged into out-ple-L{li:03d}.safetensors)
    for li in sorted(ple_layers):
        ppath = os.path.join(outdir, f"out-ple-L{li:03d}.safetensors")
        if os.path.exists(ppath):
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
    w = rng.standard_normal((16, 64)).astype(np.float32) * 0.2
    q, s = quant_int4_rows(w)
    lo = (q & 0x0F).astype(np.int32) - 8
    hi = (q >> 4).astype(np.int32) - 8
    deq = np.empty_like(w)
    deq[:, 0::2] = lo * s[:, None]
    deq[:, 1::2] = hi * s[:, None]
    err = np.abs(w - deq).max()
    assert err < 0.08, f"int4 roundtrip error too high: {err}"
    print(f"selftest PASS (max int4 err={err:.4f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir")
    ap.add_argument("--outdir")
    ap.add_argument("--xbits", type=int, default=4, choices=(4, 8))
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    else:
        assert args.indir and args.outdir, "--indir and --outdir required"
        convert(args.indir, args.outdir, args.xbits)
