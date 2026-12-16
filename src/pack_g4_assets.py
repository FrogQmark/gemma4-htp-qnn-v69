#!/usr/bin/env python3
"""Stream-pack Gemma 4 E2B CPU assets (<200 MB host RAM):
- embed_int8.bin : 262144 x (float32 scale, int8[1536]), scale already includes *sqrt(1536)
- ple_int8.bin   : 262144 x 35 x (float32 scale, int8[256]), scale already includes *sqrt(256)
- ple_cpu.bin    : PLE4 header + pm_norm[256] fp32 + pm_proj_scale[8960] fp32 (with *1536^-0.5) + pm_proj_q[8960,1536] int8
- g4_tok.bin     : packed tokenizer lookup tables
"""

import json
import math
import os
import struct
import numpy as np
import torch
from safetensors import safe_open

SNAP = r"G:\moto_temp\g4_qat_snap"
ST_PATH = os.path.join(SNAP, "model.safetensors")
TOK_IN = os.path.join(SNAP, "tokenizer.json")
OUT_DIR = r"G:\moto_temp\qnn_llm\gemma4_e2b\ctx_v69_opt"

V = 262144
H_DIM = 1536
NUM_LAYERS = 35
PLE_DIM = 256


def pack_embed(sf):
    out_path = os.path.join(OUT_DIR, "embed_int8.bin")
    emb_s = sf.get_slice("model.language_model.embed_tokens.weight")
    mul = math.sqrt(H_DIM)
    chunk = 8192
    rec_dtype = np.dtype([("scale", "<f4"), ("q", "i1", (H_DIM,))])
    max_err = 0.0
    with open(out_path, "wb") as f:
        for start in range(0, V, chunk):
            end = min(start + chunk, V)
            w = emb_s[start:end].float().numpy() * mul
            amax = np.max(np.abs(w), axis=1, keepdims=True)
            scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
            q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
            recs = np.empty(end - start, dtype=rec_dtype)
            recs["scale"] = scale[:, 0]
            recs["q"] = q
            f.write(recs.tobytes())
            if start == 0:
                rec = q.astype(np.float32) * scale
                max_err = float(np.max(np.abs(w - rec)))
    print(f"Packed {out_path}: {os.path.getsize(out_path):,} bytes, max_err={max_err:.5f}", flush=True)


def pack_ple_table(sf):
    out_path = os.path.join(OUT_DIR, "ple_int8.bin")
    ple_s = sf.get_slice("model.language_model.embed_tokens_per_layer.weight")
    mul = math.sqrt(PLE_DIM)  # 16.0
    chunk = 1024  # 1024 * 8960 * 4 = ~36 MB RAM
    rec_dtype = np.dtype([("scale", "<f4"), ("q", "i1", (PLE_DIM,))])
    cos_min = 1.0
    with open(out_path, "wb") as f:
        for start in range(0, V, chunk):
            end = min(start + chunk, V)
            n = end - start
            w = (ple_s[start:end].float().numpy() * mul).reshape(n, NUM_LAYERS, PLE_DIM)
            amax = np.max(np.abs(w), axis=2, keepdims=True)
            scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
            q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
            recs = np.empty((n, NUM_LAYERS), dtype=rec_dtype)
            recs["scale"] = scale[:, :, 0]
            recs["q"] = q
            f.write(recs.tobytes())
            if start == 0:
                rec = q.astype(np.float32) * scale
                # check cos per vector where norm > 1e-3
                wn = np.linalg.norm(w, axis=2)
                rn = np.linalg.norm(rec, axis=2)
                mask = (wn > 1e-3) & (rn > 1e-3)
                cs = np.sum(w * rec, axis=2)[mask] / (wn[mask] * rn[mask])
                cos_min = float(np.min(cs))
    print(f"Packed {out_path}: {os.path.getsize(out_path):,} bytes, sample min_cos={cos_min:.6f}", flush=True)


def pack_ple_cpu(sf):
    out_path = os.path.join(OUT_DIR, "ple_cpu.bin")
    pm_norm = sf.get_tensor("model.language_model.per_layer_projection_norm.weight").float().numpy().astype(np.float32)
    pm_proj = sf.get_tensor("model.language_model.per_layer_model_projection.weight").float().numpy()  # [8960, 1536]
    inv_sqrt_h = H_DIM ** -0.5

    amax = np.max(np.abs(pm_proj), axis=1, keepdims=True)
    raw_scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(pm_proj / raw_scale), -127, 127).astype(np.int8)
    eff_scale = (raw_scale[:, 0] * inv_sqrt_h).astype(np.float32)

    # Parity check on random input
    rng = np.random.default_rng(0)
    x = rng.standard_normal(H_DIM).astype(np.float32)
    ref = (pm_proj @ x) * inv_sqrt_h
    sim = (q.astype(np.float32) @ x) * eff_scale
    cos = float(np.dot(ref, sim) / (np.linalg.norm(ref) * np.linalg.norm(sim)))

    with open(out_path, "wb") as f:
        f.write(struct.pack("<4I", 0x454C5034, NUM_LAYERS, H_DIM, PLE_DIM))
        f.write(pm_norm.tobytes())
        f.write(eff_scale.tobytes())
        f.write(q.tobytes())
    print(f"Packed {out_path}: {os.path.getsize(out_path):,} bytes, pm_proj int8 cos={cos:.6f}", flush=True)


def fnv1a_64(b: bytes) -> int:
    h = 14695981039346656037
    for x in b:
        h ^= x
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def pack_tokenizer():
    out_path = os.path.join(OUT_DIR, "g4_tok.bin")
    with open(TOK_IN, "r", encoding="utf-8") as f:
        t = json.load(f)
    vocab = t["model"]["vocab"]
    merges = t["model"]["merges"]
    assert len(vocab) == V, f"vocab={len(vocab)} != {V}"

    id_to_tok = [b""] * V
    for s, idx in vocab.items():
        id_to_tok[idx] = s.encode("utf-8")

    byte_tok_ids = np.full(256, -1, dtype=np.int32)
    for b in range(256):
        key = f"<0x{b:02X}>"
        if key in vocab:
            byte_tok_ids[b] = vocab[key]

    id_to_detok = [b""] * V
    for idx, tb in enumerate(id_to_tok):
        if len(tb) == 6 and tb.startswith(b"<0x") and tb.endswith(b">"):
            try:
                id_to_detok[idx] = bytes([int(tb[3:5].decode("ascii"), 16)])
                continue
            except Exception:
                pass
        id_to_detok[idx] = tb.decode("utf-8", errors="replace").replace("\u2581", " ").encode("utf-8")

    pool = bytearray()
    tok_off = np.zeros(V, dtype=np.uint32)
    tok_len = np.zeros(V, dtype=np.uint16)
    detok_off = np.zeros(V, dtype=np.uint32)
    detok_len = np.zeros(V, dtype=np.uint16)
    for i in range(V):
        b = id_to_tok[i]
        tok_off[i] = len(pool)
        tok_len[i] = len(b)
        pool.extend(b)
    for i in range(V):
        b = id_to_detok[i]
        detok_off[i] = len(pool)
        detok_len[i] = len(b)
        pool.extend(b)

    tok_cap = 524288
    tok_ht = np.zeros(tok_cap, dtype=np.dtype([("hash", "<u8"), ("id", "<i4"), ("pad", "<i4")]))
    tok_ht["id"] = -1
    mask_t = tok_cap - 1
    for i in range(V):
        h = fnv1a_64(id_to_tok[i])
        slot = h & mask_t
        while tok_ht[slot]["id"] != -1:
            slot = (slot + 1) & mask_t
        tok_ht[slot]["hash"] = h
        tok_ht[slot]["id"] = i

    merge_cap = 1048576
    merge_ht = np.zeros(merge_cap, dtype=np.dtype([("key", "<u8"), ("merged", "<i4"), ("rank", "<i4")]))
    merge_ht["rank"] = -1
    mask_m = merge_cap - 1
    for rank, pair in enumerate(merges):
        if isinstance(pair, str):
            sp = pair.split(" ")
            a, b = sp[0], sp[1]
        else:
            a, b = pair[0], pair[1]
        ia = vocab.get(a, -1)
        ib = vocab.get(b, -1)
        im = vocab.get(a + b, -1)
        if ia < 0 or ib < 0 or im < 0:
            continue
        key = (ia << 32) | ib
        h = ((key * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF) >> 44
        slot = h & mask_m
        while merge_ht[slot]["rank"] != -1:
            slot = (slot + 1) & mask_m
        merge_ht[slot]["key"] = key
        merge_ht[slot]["merged"] = im
        merge_ht[slot]["rank"] = rank

    with open(out_path, "wb") as f:
        f.write(struct.pack("<5I", 0x4B4F5434, V, len(pool), tok_cap, merge_cap))
        f.write(byte_tok_ids.tobytes())
        f.write(tok_off.tobytes())
        f.write(tok_len.tobytes())
        f.write(detok_off.tobytes())
        f.write(detok_len.tobytes())
        f.write(pool)
        f.write(tok_ht.tobytes())
        f.write(merge_ht.tobytes())
    print(f"Packed {out_path}: {os.path.getsize(out_path):,} bytes", flush=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    sf = safe_open(ST_PATH, framework="pt", device="cpu")
    pack_embed(sf)
    pack_ple_cpu(sf)
    pack_ple_table(sf)
    del sf
    pack_tokenizer()


if __name__ == "__main__":
    main()
