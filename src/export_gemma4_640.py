#!/usr/bin/env python3
"""Low-RAM (<2.5 GB/stage) Gemma 4 E2B QAT exporter for QNN HTP V69 (CTX=640, no sliding window, LPBQ b128 all-4bit).

5-Shard Architecture:
  - Shard 1A: Layers 0..7   (8 layers). LPBQ W4 (b128, 768-tiled) + W8 (k/v/ple) + W16 norms.
  - Shard 1B: Layers 8..14  (7 layers, including shared KV sources L13 & L14).
  - Shard 2 : Layers 15..24 (10 double-wide MLP layers, shared KV from L13 & L14).
  - Shard 3 : Layers 25..34 (10 double-wide MLP layers, shared KV from L13 & L14).
  - Shard 4 : Final ScaledRMSNorm (W16) + tied lm_head (LPBQ W4 b128, 768-tiled) + [16, 16384] ArgMax (AR=1).
"""

import argparse
import gc
import json
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

SNAP = r"G:\moto_temp\g4_qat_snap"
ST_PATH = os.path.join(SNAP, "model.safetensors")
CFG_PATH = os.path.join(SNAP, "config.json")
OUT_DIR = r"E:\moto_temp\qnn_tmp\g4_640"

MAX_PAST = 640
AR_VERIFY = 4
AR_PREFILL = 32
H_DIM = 1536
PLE_DIM = 256
NUM_LAYERS = 35
TILE = 768
LPBQ_BLOCK = 32


def conv1x1(w: torch.Tensor) -> nn.Conv2d:
    c = nn.Conv2d(w.shape[1], w.shape[0], kernel_size=1, bias=False)
    c.weight.data.copy_(w.unsqueeze(-1).unsqueeze(-1))
    return c


def split_sizes(dim: int, max_tile: int = TILE) -> list[int]:
    if dim <= max_tile:
        return [dim]
    out, rem = [], dim
    while rem > 0:
        t = min(max_tile, rem)
        out.append(t)
        rem -= t
    return out


class TiledConvOut(nn.Module):
    def __init__(self, w: torch.Tensor):
        super().__init__()
        oc, ic = w.shape
        sizes = [oc] if (oc * ic <= 1_200_000) else split_sizes(oc, TILE)
        self.convs = nn.ModuleList()
        off = 0
        for sz in sizes:
            self.convs.append(conv1x1(w[off : off + sz]))
            off += sz

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.convs) == 1:
            return self.convs[0](x)
        return torch.cat([c(x) for c in self.convs], dim=1)


class TiledConvIn(nn.Module):
    def __init__(self, w: torch.Tensor):
        super().__init__()
        oc, ic = w.shape
        self.sizes = [ic] if (oc * ic <= 1_200_000) else split_sizes(ic, TILE)
        self.convs = nn.ModuleList()
        off = 0
        for sz in self.sizes:
            self.convs.append(conv1x1(w[:, off : off + sz]))
            off += sz

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.convs) == 1:
            return self.convs[0](x)
        xs = torch.split(x, self.sizes, dim=1)
        out = self.convs[0](xs[0])
        for xi, ci in zip(xs[1:], self.convs[1:]):
            out = out + ci(xi)
        return out


class UnitRMSNorm(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)


class ScaledRMSNorm(nn.Module):
    def __init__(self, w: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.register_buffer("w", w.float())
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps) * self.w


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


class Gemma4LayerOpt(nn.Module):
    def __init__(self, sf, idx: int, is_sliding: bool, is_kv_shared: bool):
        super().__init__()
        p = f"model.language_model.layers.{idx}."
        self.is_sliding = is_sliding
        self.is_kv_shared = is_kv_shared
        self.hd = 256 if is_sliding else 512

        self.in_norm = ScaledRMSNorm(sf.get_tensor(p + "input_layernorm.weight"), 1e-6)
        self.pa_norm = ScaledRMSNorm(sf.get_tensor(p + "post_attention_layernorm.weight"), 1e-6)
        self.pf_norm = ScaledRMSNorm(sf.get_tensor(p + "pre_feedforward_layernorm.weight"), 1e-6)
        self.pff_norm = ScaledRMSNorm(sf.get_tensor(p + "post_feedforward_layernorm.weight"), 1e-6)
        self.pple_norm = ScaledRMSNorm(sf.get_tensor(p + "post_per_layer_input_norm.weight"), 1e-6)
        self.layer_scalar = float(sf.get_tensor(p + "layer_scalar").float().item())

        self.q_proj = TiledConvOut(sf.get_tensor(p + "self_attn.q_proj.weight").float())
        self.o_proj = TiledConvIn(sf.get_tensor(p + "self_attn.o_proj.weight").float())
        self.q_norm = ScaledRMSNorm(sf.get_tensor(p + "self_attn.q_norm.weight"), 1e-6)

        if not is_kv_shared:
            self.k_proj = conv1x1(sf.get_tensor(p + "self_attn.k_proj.weight").float())
            self.v_proj = conv1x1(sf.get_tensor(p + "self_attn.v_proj.weight").float())
            self.k_norm = ScaledRMSNorm(sf.get_tensor(p + "self_attn.k_norm.weight"), 1e-6)
            self.v_rms = UnitRMSNorm(1e-6)

        self.gate_proj = TiledConvOut(sf.get_tensor(p + "mlp.gate_proj.weight").float())
        self.up_proj = TiledConvOut(sf.get_tensor(p + "mlp.up_proj.weight").float())
        self.down_proj = TiledConvIn(sf.get_tensor(p + "mlp.down_proj.weight").float())
        self.ple_gate = conv1x1(sf.get_tensor(p + "per_layer_input_gate.weight").float())
        self.ple_proj = conv1x1(sf.get_tensor(p + "per_layer_projection.weight").float())

    def forward(self, h, ple_i, m2d, cos, sin, c2, s2, k_in, v_in, ar: int):
        res = h
        x4 = self.in_norm(h).t().view(1, H_DIM, 1, ar)
        q = self.q_norm(self.q_proj(x4).view(8, self.hd, ar).permute(0, 2, 1)).reshape(8 * ar, self.hd)

        if self.is_sliding:
            q1, q2 = torch.split(q, 128, dim=-1)
            q_rope = torch.cat([q1 * c2 - q2 * s2, q2 * c2 + q1 * s2], dim=-1)
        else:
            qr1, qp1, qr2, qp2 = torch.split(q, [64, 192, 64, 192], dim=-1)
            q_rope = torch.cat([qr1 * c2 - qr2 * s2, qp1, qr2 * c2 + qr1 * s2, qp2], dim=-1)

        if not self.is_kv_shared:
            k = self.k_norm(self.k_proj(x4).view(self.hd, ar).t())
            if self.is_sliding:
                k1, k2 = torch.split(k, 128, dim=-1)
                k = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
            else:
                kr1, kp1, kr2, kp2 = torch.split(k, [64, 192, 64, 192], dim=-1)
                k = torch.cat([kr1 * cos - kr2 * sin, kp1, kr2 * cos + kr1 * sin, kp2], dim=-1)
            v = self.v_rms(self.v_proj(x4).view(self.hd, ar).t())
            k_full = torch.cat([k_in.squeeze(0), k], dim=0)
            v_full = torch.cat([v_in.squeeze(0), v], dim=0)
            k_ret, v_ret = k.unsqueeze(0), v.unsqueeze(0)
        else:
            k_full, v_full = k_in, v_in
            k_ret, v_ret = None, None

        scores = torch.matmul(q_rope, k_full.transpose(0, 1)) + m2d
        probs = F.softmax(scores, dim=-1)
        ao = torch.matmul(probs, v_full).view(8, ar, self.hd)
        o_in = ao.permute(0, 2, 1).reshape(1, 8 * self.hd, 1, ar)
        h = res + self.pa_norm(self.o_proj(o_in).view(H_DIM, ar).t())

        res = h
        fi = self.pf_norm(h).t().view(1, H_DIM, 1, ar)
        ff = self.down_proj(gelu_tanh(self.gate_proj(fi)) * self.up_proj(fi)).view(H_DIM, ar).t()
        h = res + self.pff_norm(ff)

        res = h
        pg = gelu_tanh(self.ple_gate(h.t().view(1, H_DIM, 1, ar))) * ple_i
        h = (res + self.pple_norm(self.ple_proj(pg).view(H_DIM, ar).t())) * self.layer_scalar
        return h, k_ret, v_ret


class ShardKVModule(nn.Module):
    """Used for Shard 1A (layers 0..7) and Shard 1B (layers 8..14)."""
    def __init__(self, sf, lt, start_idx: int, end_idx: int, ar: int):
        super().__init__()
        self.ar = ar
        self.n_l = end_idx - start_idx
        self.layers = nn.ModuleList([
            Gemma4LayerOpt(sf, i, lt[i] == "sliding_attention", False) for i in range(start_idx, end_idx)
        ])

    def forward(self, hidden, ple_in, mask, cos_s, sin_s, cos_f, sin_f, *past_kv):
        ple4 = ple_in.t().view(1, self.n_l * PLE_DIM, 1, self.ar)
        m2d = torch.cat([mask.squeeze(0)] * 8, dim=0)
        c2s, s2s = torch.cat([cos_s] * 8, dim=0), torch.cat([sin_s] * 8, dim=0)
        c2f, s2f = torch.cat([cos_f] * 8, dim=0), torch.cat([sin_f] * 8, dim=0)
        out_kv = []
        for idx, layer in enumerate(self.layers):
            c, s, c2, s2 = (cos_s, sin_s, c2s, s2s) if layer.is_sliding else (cos_f, sin_f, c2f, s2f)
            ple_i = ple4[:, idx * PLE_DIM : (idx + 1) * PLE_DIM, :, :]
            hidden, ko, vo = layer(hidden, ple_i, m2d, c, s, c2, s2, past_kv[2 * idx], past_kv[2 * idx + 1], self.ar)
            out_kv.extend([ko, vo])
        return (hidden, *out_kv)


class ShardSharedKVModule(nn.Module):
    """Used for Shard 2 (layers 15..24) and Shard 3 (layers 25..34)."""
    def __init__(self, sf, lt, start_idx: int, end_idx: int, ar: int):
        super().__init__()
        self.ar = ar
        self.n_l = end_idx - start_idx
        self.layers = nn.ModuleList([
            Gemma4LayerOpt(sf, i, lt[i] == "sliding_attention", True) for i in range(start_idx, end_idx)
        ])

    def forward(self, hidden, ple_in, mask, cos_s, sin_s, cos_f, sin_f, pk13, pv13, pk14, pv14, ck13, cv13, ck14, cv14):
        ple4 = ple_in.t().view(1, self.n_l * PLE_DIM, 1, self.ar)
        m2d = torch.cat([mask.squeeze(0)] * 8, dim=0)
        c2s, s2s = torch.cat([cos_s] * 8, dim=0), torch.cat([sin_s] * 8, dim=0)
        c2f, s2f = torch.cat([cos_f] * 8, dim=0), torch.cat([sin_f] * 8, dim=0)
        k_full_s = torch.cat([pk13.squeeze(0), ck13.squeeze(0)], dim=0)
        v_full_s = torch.cat([pv13.squeeze(0), cv13.squeeze(0)], dim=0)
        k_full_f = torch.cat([pk14.squeeze(0), ck14.squeeze(0)], dim=0)
        v_full_f = torch.cat([pv14.squeeze(0), cv14.squeeze(0)], dim=0)
        for idx, layer in enumerate(self.layers):
            if layer.is_sliding:
                c, s, c2, s2, kf, vf = cos_s, sin_s, c2s, s2s, k_full_s, v_full_s
            else:
                c, s, c2, s2, kf, vf = cos_f, sin_f, c2f, s2f, k_full_f, v_full_f
            ple_i = ple4[:, idx * PLE_DIM : (idx + 1) * PLE_DIM, :, :]
            hidden, _, _ = layer(hidden, ple_i, m2d, c, s, c2, s2, kf, vf, self.ar)
        return hidden


class Shard4ArgMax(nn.Module):
    def __init__(self, sf):
        super().__init__()
        self.norm = ScaledRMSNorm(sf.get_tensor("model.language_model.norm.weight"), 1e-6)
        emb = sf.get_tensor("model.language_model.embed_tokens.weight").float()
        self.lm_head = TiledConvOut(emb)

    def forward(self, hidden):
        x = self.norm(hidden).t().view(1, H_DIM, 1, 1)
        chunks = self.lm_head(x).view(16, 16384)
        chunk_vals = torch.amax(chunks, dim=-1, keepdim=False)
        chunk_idx = torch.argmax(chunks, dim=-1, keepdim=False).to(torch.int32)
        return chunk_vals, chunk_idx


def build_rope_tables(max_pos: int = MAX_PAST + AR_PREFILL):
    pos = torch.arange(max_pos, dtype=torch.float32)
    inv_s = 1.0 / (10000.0 ** (torch.arange(0, 256, 2, dtype=torch.float32) / 256.0))
    fr_s = pos[:, None] * inv_s[None, :]
    inv_f = 1.0 / (1000000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 512.0))
    fr_f = pos[:, None] * inv_f[None, :]
    return (
        fr_s.cos().numpy().astype(np.float32),
        fr_s.sin().numpy().astype(np.float32),
        fr_f.cos().numpy().astype(np.float32),
        fr_f.sin().numpy().astype(np.float32),
    )


def make_mask(pos_start: int, n_valid_past: int, ar: int):
    m = np.full((1, ar, MAX_PAST + ar), -1000.0, dtype=np.float32)
    for r in range(ar):
        if n_valid_past > 0:
            m[0, r, :n_valid_past] = 0.0
        for c in range(r + 1):
            m[0, r, MAX_PAST + c] = 0.0
    return m


def save_raw(sdir: str, name: str, arr: np.ndarray) -> str:
    p = os.path.join(sdir, f"{name}.raw")
    arr.astype(np.float32, copy=False).tofile(p)
    return f"{name}:={p}"


def build_base_ov_v2(onnx_path: str, is_shard4: bool = False, boundary_in_v2: list[dict] | None = None) -> dict:
    import onnx
    from onnx.external_data_helper import uses_external_data, load_external_data_for_tensor

    om = onnx.load(onnx_path, load_external_data=False)
    base_dir = os.path.dirname(onnx_path)
    inits = {i.name: i for i in om.graph.initializer}

    def read_arr(t):
        if uses_external_data(t):
            load_external_data_for_tensor(t, base_dir)
            t.data_location = onnx.TensorProto.DEFAULT
        arr = onnx.numpy_helper.to_array(t).copy()
        t.ClearField("raw_data")
        t.ClearField("float_data")
        t.ClearField("external_data")
        return arr

    act_v2 = []
    if not is_shard4:
        act_v2.append({"name": "mask", "bw": 16, "dtype": "int", "is_sym": False, "enc_type": "PER_TENSOR", "scale": [1000.0 / 65535.0], "offset": [-65535.0]})
        for nm in ("cos_s", "sin_s", "cos_f", "sin_f"):
            act_v2.append({"name": nm, "bw": 16, "dtype": "int", "is_sym": False, "enc_type": "PER_TENSOR", "scale": [2.0 / 65535.0], "offset": [-32768.0]})
    if boundary_in_v2:
        act_v2.extend(boundary_in_v2)

    p_encs = []
    bsz = 128 if is_shard4 else LPBQ_BLOCK
    targets = ("lm_head",) if is_shard4 else ("q_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    for n in om.graph.node:
        if n.op_type == "Conv" and any(t in n.name for t in targets):
            wn = n.input[1]
            arr = read_arr(inits[wn])
            oc, ic = arr.shape[0], arr.shape[1]
            w2 = arr.reshape(oc, ic)
            wb = w2.reshape(oc, ic // bsz, bsz)
            b_req = np.maximum(np.abs(wb).max(axis=2) / 7.0, 1e-8)
            ch_sc = np.maximum(b_req.max(axis=1) / 15.0, 1e-10)
            isc = np.clip(np.ceil(b_req / ch_sc[:, None]), 1, 15).astype(int)
            p_encs.append({
                "name": wn, "bw": 8, "compressed_bw": 4, "is_sym": True, "dtype": "int",
                "enc_type": "LPBQ", "block_size": bsz,
                "scale": ch_sc.astype(float).tolist(),
                "offset": [-8] * oc,
                "per_block_int_scale": isc.reshape(-1).tolist(),
            })

    norm_cnt = 0
    for init in om.graph.initializer:
        if len(init.dims) == 1 and init.data_type == onnx.TensorProto.FLOAT and init.dims[0] >= 64:
            arr = read_arr(init)
            m = max(float(np.abs(arr).max()), 1e-6)
            p_encs.append({
                "name": init.name, "bw": 16, "is_sym": True, "dtype": "int",
                "enc_type": "PER_TENSOR", "scale": [m / 32767.0], "offset": [-32768],
            })
            norm_cnt += 1

    print(f"Overrides for {os.path.basename(onnx_path)}: {len(p_encs) - norm_cnt} LPBQ b{bsz} + {norm_cnt} W16 norms", flush=True)
    return {"version": "1.0.0", "activation_encodings": act_v2, "param_encodings": p_encs}


def run_calib():
    cal_dir = os.path.join(OUT_DIR, "cal")
    os.makedirs(cal_dir, exist_ok=True)
    with open(CFG_PATH) as f:
        lt = json.load(f)["text_config"]["layer_types"]
    tok = AutoTokenizer.from_pretrained(SNAP)
    cos_s, sin_s, cos_f, sin_f = build_rope_tables()

    sf = safe_open(ST_PATH, framework="pt", device="cpu")
    emb_s = sf.get_slice("model.language_model.embed_tokens.weight")
    ple_s = sf.get_slice("model.language_model.embed_tokens_per_layer.weight")
    pm_proj = sf.get_tensor("model.language_model.per_layer_model_projection.weight").float()
    pm_norm = sf.get_tensor("model.language_model.per_layer_projection_norm.weight").float()

    def get_inputs(token_ids: list[int]):
        S = len(token_ids)
        emb = torch.stack([emb_s[int(t)].float() for t in token_ids], 0) * math.sqrt(H_DIM)
        ple_tok = (torch.stack([ple_s[int(t)].float() for t in token_ids], 0) * math.sqrt(PLE_DIM)).view(S, NUM_LAYERS, PLE_DIM)
        ple_ctx = (emb @ pm_proj.t()) * (H_DIM ** -0.5)
        ple_ctx = (ple_ctx.view(S, NUM_LAYERS, PLE_DIM) * torch.rsqrt((ple_ctx.view(S, NUM_LAYERS, PLE_DIM) ** 2).mean(-1, keepdim=True) + 1e-6)) * pm_norm
        ple_all = ((ple_ctx + ple_tok) * (2.0 ** -0.5)).numpy().astype(np.float32)
        return emb.numpy().astype(np.float32), ple_all

    def fmt(u: str) -> list[int]:
        p = tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tok.encode(p, add_special_tokens=False)

    p_math = fmt("What is 2+2?")
    p_gram = fmt("Fix grammar and spelling: me and sarah went to the doctor yesterday she sayd i gotta take xrays")
    p_triage = fmt('Classify call transcript into JSON with fields category, priority, action: "Hi this is the IRS, pay $500 in gift cards immediately or face arrest."')
    p_long_text = " ".join([
        "Project sync notes: Priya will ship the Android NPU runner by Friday.",
        "Alex will benchmark battery drain and thermal throttling across 100 prompts.",
        "Make sure JSON outputs avoid extra markdown fences when requested strictly.",
    ] * 18)
    p_long = fmt(p_long_text)[:580]

    ar32_jobs = []
    for c_idx in range((len(p_long) + 31) // 32):
        sub = p_long[c_idx * 32 : (c_idx + 1) * 32]
        if len(sub) < 32:
            sub = sub + [sub[-1]] * (32 - len(sub))
        save = c_idx in (0, 1, 8, 16, 17)
        ar32_jobs.append(("long", c_idx * 32, c_idx * 32, sub, c_idx == 0, save))
    sub_g = p_gram[:32] if len(p_gram) >= 32 else (p_gram + [p_gram[-1]] * (32 - len(p_gram)))
    ar32_jobs.append(("gram", 0, 0, sub_g, True, True))
    t_pad = p_triage + [p_triage[-1]] * ((32 - len(p_triage) % 32) % 32)
    for c_idx in range(len(t_pad) // 32):
        ar32_jobs.append(("triage", c_idx * 32, c_idx * 32, t_pad[c_idx * 32 : (c_idx + 1) * 32], c_idx == 0, True))
    m_pad = p_math + [p_math[-1]] * (32 - len(p_math))
    ar32_jobs.append(("math", 0, 0, m_pad, True, True))

    ar1_jobs = [("gram_ar1", pos, pos, tid, pos == 0, True) for pos, tid in enumerate(p_gram)]
    ar4_jobs = []
    for c_idx in range(min(4, len(p_gram) // 4)):
        ar4_jobs.append(("gram_ar4", c_idx * 4, c_idx * 4, p_gram[c_idx * 4 : (c_idx + 1) * 4], c_idx == 0, True))
    print(f"Calib plan: {len([j for j in ar32_jobs if j[5]])} AR=32 + {len(ar4_jobs)} AR=4 + {len(ar1_jobs)} AR=1", flush=True)

    def run_kv_phase(phase_tag: str, start_idx: int, end_idx: int, h_in_name: str, h_out_name: str, ple_name: str):
        print(f"=== Calib {phase_tag} (layers {start_idx}..{end_idx-1}) ===", flush=True)
        m1 = ShardKVModule(sf, lt, start_idx, end_idx, 1).eval()
        m4 = ShardKVModule(sf, lt, start_idx, end_idx, AR_VERIFY).eval()
        m32 = ShardKVModule(sf, lt, start_idx, end_idx, AR_PREFILL).eval()
        n_l = end_idx - start_idx
        def empty_kv():
            return [np.zeros((1, MAX_PAST, 256 if lt[i] == "sliding_attention" else 512), dtype=np.float32) for i in range(start_idx, end_idx) for _ in (0, 1)]
        l32, l4, l1, recs32, recs4, recs1 = [], [], [], [], [], []
        with torch.no_grad():
            kv = empty_kv()
            for idx, (tag, pos0, n_vp, tids, reset, save) in enumerate(ar32_jobs):
                if reset: kv = empty_kv()
                sdir = os.path.join(cal_dir, f"c32_{idx}_{tag}")
                if start_idx == 0:
                    os.makedirs(sdir, exist_ok=True)
                    emb, ple = get_inputs(tids)
                    ms = make_mask(pos0, n_vp, AR_PREFILL)
                    cs, ss = cos_s[pos0 : pos0 + AR_PREFILL], sin_s[pos0 : pos0 + AR_PREFILL]
                    cf, sf_t = cos_f[pos0 : pos0 + AR_PREFILL], sin_f[pos0 : pos0 + AR_PREFILL]
                    save_raw(sdir, "emb", emb)
                    save_raw(sdir, "mask", ms)
                    save_raw(sdir, "cos_s", cs); save_raw(sdir, "sin_s", ss)
                    save_raw(sdir, "cos_f", cf); save_raw(sdir, "sin_f", sf_t)
                    save_raw(sdir, "ple_s1a", ple[:, 0:8, :].reshape(AR_PREFILL, 8 * PLE_DIM))
                    save_raw(sdir, "ple_s1b", ple[:, 8:15, :].reshape(AR_PREFILL, 7 * PLE_DIM))
                    save_raw(sdir, "ple_s2",  ple[:, 15:25, :].reshape(AR_PREFILL, 10 * PLE_DIM))
                    save_raw(sdir, "ple_s3",  ple[:, 25:35, :].reshape(AR_PREFILL, 10 * PLE_DIM))
                else:
                    emb = np.fromfile(os.path.join(sdir, f"{h_in_name}.raw"), np.float32).reshape(AR_PREFILL, H_DIM)
                    ms = np.fromfile(os.path.join(sdir, "mask.raw"), np.float32).reshape(1, AR_PREFILL, MAX_PAST + AR_PREFILL)
                    cs = np.fromfile(os.path.join(sdir, "cos_s.raw"), np.float32).reshape(AR_PREFILL, 128)
                    ss = np.fromfile(os.path.join(sdir, "sin_s.raw"), np.float32).reshape(AR_PREFILL, 128)
                    cf = np.fromfile(os.path.join(sdir, "cos_f.raw"), np.float32).reshape(AR_PREFILL, 64)
                    sf_t = np.fromfile(os.path.join(sdir, "sin_f.raw"), np.float32).reshape(AR_PREFILL, 64)
                pl = np.fromfile(os.path.join(sdir, f"{ple_name}.raw"), np.float32).reshape(AR_PREFILL, n_l * PLE_DIM)
                if save:
                    parts = [
                        f"hidden_in:={os.path.join(sdir, h_in_name + '.raw')}",
                        f"ple_in:={os.path.join(sdir, ple_name + '.raw')}",
                        f"mask:={os.path.join(sdir, 'mask.raw')}",
                        f"cos_s:={os.path.join(sdir, 'cos_s.raw')}", f"sin_s:={os.path.join(sdir, 'sin_s.raw')}",
                        f"cos_f:={os.path.join(sdir, 'cos_f.raw')}", f"sin_f:={os.path.join(sdir, 'sin_f.raw')}",
                    ]
                    for li in range(n_l):
                        gi = start_idx + li
                        parts.append(save_raw(sdir, f"pk_{gi}", kv[2 * li]))
                        parts.append(save_raw(sdir, f"pv_{gi}", kv[2 * li + 1]))
                    l32.append(" ".join(parts))
                    recs32.append(sdir)
                outs = m32(torch.from_numpy(emb), torch.from_numpy(pl), torch.from_numpy(ms),
                           torch.from_numpy(cs), torch.from_numpy(ss), torch.from_numpy(cf), torch.from_numpy(sf_t),
                           *[torch.from_numpy(x) for x in kv])
                save_raw(sdir, h_out_name, outs[0].numpy().copy())
                if start_idx == 8:
                    # 13 = idx 5, 14 = idx 6
                    save_raw(sdir, "ck13", outs[1 + 2 * 5].numpy().copy()); save_raw(sdir, "cv13", outs[2 + 2 * 5].numpy().copy())
                    save_raw(sdir, "ck14", outs[1 + 2 * 6].numpy().copy()); save_raw(sdir, "cv14", outs[2 + 2 * 6].numpy().copy())
                for li in range(n_l):
                    kv[2 * li][0, pos0 : pos0 + AR_PREFILL] = outs[1 + 2 * li][0].numpy()
                    kv[2 * li + 1][0, pos0 : pos0 + AR_PREFILL] = outs[2 + 2 * li][0].numpy()

            kv = empty_kv()
            for idx, (tag, pos0, n_vp, tids, reset, save) in enumerate(ar4_jobs):
                if reset: kv = empty_kv()
                sdir = os.path.join(cal_dir, f"c4_{idx}_{tag}")
                if start_idx == 0:
                    os.makedirs(sdir, exist_ok=True)
                    emb, ple = get_inputs(tids)
                    ms = make_mask(pos0, n_vp, AR_VERIFY)
                    cs, ss = cos_s[pos0 : pos0 + AR_VERIFY], sin_s[pos0 : pos0 + AR_VERIFY]
                    cf, sf_t = cos_f[pos0 : pos0 + AR_VERIFY], sin_f[pos0 : pos0 + AR_VERIFY]
                    save_raw(sdir, "emb", emb); save_raw(sdir, "mask", ms)
                    save_raw(sdir, "cos_s", cs); save_raw(sdir, "sin_s", ss)
                    save_raw(sdir, "cos_f", cf); save_raw(sdir, "sin_f", sf_t)
                    save_raw(sdir, "ple_s1a", ple[:, 0:8, :].reshape(AR_VERIFY, 8 * PLE_DIM))
                    save_raw(sdir, "ple_s1b", ple[:, 8:15, :].reshape(AR_VERIFY, 7 * PLE_DIM))
                    save_raw(sdir, "ple_s2",  ple[:, 15:25, :].reshape(AR_VERIFY, 10 * PLE_DIM))
                    save_raw(sdir, "ple_s3",  ple[:, 25:35, :].reshape(AR_VERIFY, 10 * PLE_DIM))
                else:
                    emb = np.fromfile(os.path.join(sdir, f"{h_in_name}.raw"), np.float32).reshape(AR_VERIFY, H_DIM)
                    ms = np.fromfile(os.path.join(sdir, "mask.raw"), np.float32).reshape(1, AR_VERIFY, MAX_PAST + AR_VERIFY)
                    cs = np.fromfile(os.path.join(sdir, "cos_s.raw"), np.float32).reshape(AR_VERIFY, 128)
                    ss = np.fromfile(os.path.join(sdir, "sin_s.raw"), np.float32).reshape(AR_VERIFY, 128)
                    cf = np.fromfile(os.path.join(sdir, "cos_f.raw"), np.float32).reshape(AR_VERIFY, 64)
                    sf_t = np.fromfile(os.path.join(sdir, "sin_f.raw"), np.float32).reshape(AR_VERIFY, 64)
                pl = np.fromfile(os.path.join(sdir, f"{ple_name}.raw"), np.float32).reshape(AR_VERIFY, n_l * PLE_DIM)
                parts = [
                    f"hidden_in:={os.path.join(sdir, h_in_name + '.raw')}",
                    f"ple_in:={os.path.join(sdir, ple_name + '.raw')}",
                    f"mask:={os.path.join(sdir, 'mask.raw')}",
                    f"cos_s:={os.path.join(sdir, 'cos_s.raw')}", f"sin_s:={os.path.join(sdir, 'sin_s.raw')}",
                    f"cos_f:={os.path.join(sdir, 'cos_f.raw')}", f"sin_f:={os.path.join(sdir, 'sin_f.raw')}",
                ]
                for li in range(n_l):
                    gi = start_idx + li
                    parts.append(save_raw(sdir, f"pk_{gi}", kv[2 * li]))
                    parts.append(save_raw(sdir, f"pv_{gi}", kv[2 * li + 1]))
                l4.append(" ".join(parts))
                recs4.append(sdir)
                outs = m4(torch.from_numpy(emb), torch.from_numpy(pl), torch.from_numpy(ms),
                          torch.from_numpy(cs), torch.from_numpy(ss), torch.from_numpy(cf), torch.from_numpy(sf_t),
                          *[torch.from_numpy(x) for x in kv])
                save_raw(sdir, h_out_name, outs[0].numpy().copy())
                if start_idx == 8:
                    save_raw(sdir, "ck13", outs[1 + 2 * 5].numpy().copy()); save_raw(sdir, "cv13", outs[2 + 2 * 5].numpy().copy())
                    save_raw(sdir, "ck14", outs[1 + 2 * 6].numpy().copy()); save_raw(sdir, "cv14", outs[2 + 2 * 6].numpy().copy())
                for li in range(n_l):
                    kv[2 * li][0, pos0 : pos0 + AR_VERIFY] = outs[1 + 2 * li][0].numpy()
                    kv[2 * li + 1][0, pos0 : pos0 + AR_VERIFY] = outs[2 + 2 * li][0].numpy()

            kv = empty_kv()
            for idx, (tag, pos, n_vp, tid, reset, save) in enumerate(ar1_jobs):
                if reset: kv = empty_kv()
                sdir = os.path.join(cal_dir, f"a1_{idx}_{tag}")
                if start_idx == 0:
                    os.makedirs(sdir, exist_ok=True)
                    emb, ple = get_inputs([tid])
                    ms = make_mask(pos, n_vp, 1)
                    cs, ss = cos_s[pos : pos + 1], sin_s[pos : pos + 1]
                    cf, sf_t = cos_f[pos : pos + 1], sin_f[pos : pos + 1]
                    save_raw(sdir, "emb", emb); save_raw(sdir, "mask", ms)
                    save_raw(sdir, "cos_s", cs); save_raw(sdir, "sin_s", ss)
                    save_raw(sdir, "cos_f", cf); save_raw(sdir, "sin_f", sf_t)
                    save_raw(sdir, "ple_s1a", ple[:, 0:8, :].reshape(1, 8 * PLE_DIM))
                    save_raw(sdir, "ple_s1b", ple[:, 8:15, :].reshape(1, 7 * PLE_DIM))
                    save_raw(sdir, "ple_s2",  ple[:, 15:25, :].reshape(1, 10 * PLE_DIM))
                    save_raw(sdir, "ple_s3",  ple[:, 25:35, :].reshape(1, 10 * PLE_DIM))
                else:
                    emb = np.fromfile(os.path.join(sdir, f"{h_in_name}.raw"), np.float32).reshape(1, H_DIM)
                    ms = np.fromfile(os.path.join(sdir, "mask.raw"), np.float32).reshape(1, 1, MAX_PAST + 1)
                    cs = np.fromfile(os.path.join(sdir, "cos_s.raw"), np.float32).reshape(1, 128)
                    ss = np.fromfile(os.path.join(sdir, "sin_s.raw"), np.float32).reshape(1, 128)
                    cf = np.fromfile(os.path.join(sdir, "cos_f.raw"), np.float32).reshape(1, 64)
                    sf_t = np.fromfile(os.path.join(sdir, "sin_f.raw"), np.float32).reshape(1, 64)
                pl = np.fromfile(os.path.join(sdir, f"{ple_name}.raw"), np.float32).reshape(1, n_l * PLE_DIM)
                parts = [
                    f"hidden_in:={os.path.join(sdir, h_in_name + '.raw')}",
                    f"ple_in:={os.path.join(sdir, ple_name + '.raw')}",
                    f"mask:={os.path.join(sdir, 'mask.raw')}",
                    f"cos_s:={os.path.join(sdir, 'cos_s.raw')}", f"sin_s:={os.path.join(sdir, 'sin_s.raw')}",
                    f"cos_f:={os.path.join(sdir, 'cos_f.raw')}", f"sin_f:={os.path.join(sdir, 'sin_f.raw')}",
                ]
                for li in range(n_l):
                    gi = start_idx + li
                    parts.append(save_raw(sdir, f"pk_{gi}", kv[2 * li]))
                    parts.append(save_raw(sdir, f"pv_{gi}", kv[2 * li + 1]))
                l1.append(" ".join(parts))
                recs1.append(sdir)
                outs = m1(torch.from_numpy(emb), torch.from_numpy(pl), torch.from_numpy(ms),
                          torch.from_numpy(cs), torch.from_numpy(ss), torch.from_numpy(cf), torch.from_numpy(sf_t),
                          *[torch.from_numpy(x) for x in kv])
                save_raw(sdir, h_out_name, outs[0].numpy().copy())
                if start_idx == 8:
                    save_raw(sdir, "ck13", outs[1 + 2 * 5].numpy().copy()); save_raw(sdir, "cv13", outs[2 + 2 * 5].numpy().copy())
                    save_raw(sdir, "ck14", outs[1 + 2 * 6].numpy().copy()); save_raw(sdir, "cv14", outs[2 + 2 * 6].numpy().copy())
                for li in range(n_l):
                    kv[2 * li][0, pos] = outs[1 + 2 * li][0, 0].numpy()
                    kv[2 * li + 1][0, pos] = outs[2 + 2 * li][0, 0].numpy()
        del m1, m4, m32, kv
        gc.collect()
        return l32, l4, l1, recs32, recs4, recs1

    c1a_32, c1a_4, c1a_1, recs32, recs4, recs1 = run_kv_phase("Shard 1A", 0, 8, "emb", "h1a", "ple_s1a")
    c1b_32, c1b_4, c1b_1, _, _, _ = run_kv_phase("Shard 1B", 8, 15, "h1a", "h12", "ple_s1b")

    def run_shared_phase(phase_tag, start_idx, end_idx, h_in_name, h_out_name, ple_name):
        print(f"=== Calib {phase_tag} (layers {start_idx}..{end_idx-1}) ===", flush=True)
        m1 = ShardSharedKVModule(sf, lt, start_idx, end_idx, 1).eval()
        m4 = ShardSharedKVModule(sf, lt, start_idx, end_idx, AR_VERIFY).eval()
        m32 = ShardSharedKVModule(sf, lt, start_idx, end_idx, AR_PREFILL).eval()
        l32, l4, l1 = [], [], []
        with torch.no_grad():
            for ar, mod, recs, lines_out in [(AR_PREFILL, m32, recs32, l32), (AR_VERIFY, m4, recs4, l4), (1, m1, recs1, l1)]:
                for sdir in recs:
                    def ld(nm, shp): return np.fromfile(os.path.join(sdir, f"{nm}.raw"), np.float32).reshape(shp)
                    hi = ld(h_in_name, (ar, H_DIM)); pl = ld(ple_name, (ar, 10 * PLE_DIM))
                    ms = ld("mask", (1, ar, MAX_PAST + ar))
                    cs = ld("cos_s", (ar, 128)); ss = ld("sin_s", (ar, 128))
                    cf = ld("cos_f", (ar, 64));  sf_t = ld("sin_f", (ar, 64))
                    pk13 = ld("pk_13", (1, MAX_PAST, 256)); pv13 = ld("pv_13", (1, MAX_PAST, 256))
                    pk14 = ld("pk_14", (1, MAX_PAST, 512)); pv14 = ld("pv_14", (1, MAX_PAST, 512))
                    ck13 = ld("ck13", (1, ar, 256)); cv13 = ld("cv13", (1, ar, 256))
                    ck14 = ld("ck14", (1, ar, 512)); cv14 = ld("cv14", (1, ar, 512))
                    in_list = [
                        f"hidden_in:={os.path.join(sdir, h_in_name + '.raw')}",
                        f"ple_in:={os.path.join(sdir, ple_name + '.raw')}",
                        f"mask:={os.path.join(sdir, 'mask.raw')}",
                        f"cos_s:={os.path.join(sdir, 'cos_s.raw')}", f"sin_s:={os.path.join(sdir, 'sin_s.raw')}",
                        f"cos_f:={os.path.join(sdir, 'cos_f.raw')}", f"sin_f:={os.path.join(sdir, 'sin_f.raw')}",
                        f"pk13:={os.path.join(sdir, 'pk_13.raw')}", f"pv13:={os.path.join(sdir, 'pv_13.raw')}",
                        f"pk14:={os.path.join(sdir, 'pk_14.raw')}", f"pv14:={os.path.join(sdir, 'pv_14.raw')}",
                        f"ck13:={os.path.join(sdir, 'ck13.raw')}", f"cv13:={os.path.join(sdir, 'cv13.raw')}",
                        f"ck14:={os.path.join(sdir, 'ck14.raw')}", f"cv14:={os.path.join(sdir, 'cv14.raw')}",
                    ]
                    lines_out.append(" ".join(in_list))
                    ho = mod(torch.from_numpy(hi), torch.from_numpy(pl), torch.from_numpy(ms),
                             torch.from_numpy(cs), torch.from_numpy(ss), torch.from_numpy(cf), torch.from_numpy(sf_t),
                             torch.from_numpy(pk13), torch.from_numpy(pv13), torch.from_numpy(pk14), torch.from_numpy(pv14),
                             torch.from_numpy(ck13), torch.from_numpy(cv13), torch.from_numpy(ck14), torch.from_numpy(cv14)).numpy().copy()
                    save_raw(sdir, h_out_name, ho)
        del m1, m4, m32
        gc.collect()
        return l32, l4, l1

    c2_32, c2_4, c2_1 = run_shared_phase("Shard 2", 15, 25, "h12", "h23", "ple_s2")
    c3_32, c3_4, c3_1 = run_shared_phase("Shard 3", 25, 35, "h23", "h34", "ple_s3")

    c4_lines = []
    for sdir in recs32:
        h34 = np.fromfile(os.path.join(sdir, "h34.raw"), np.float32).reshape(AR_PREFILL, H_DIM)
        c4_lines.append(save_raw(sdir, "h34_last", h34[-1:, :]).replace("h34_last:=", "hidden_in:="))
    for sdir in recs1:
        c4_lines.append(f"hidden_in:={os.path.join(sdir, 'h34.raw')}")

    s4 = Shard4ArgMax(sf).eval()
    with torch.no_grad():
        h_last = np.fromfile(os.path.join(recs1[-1], "h34.raw"), np.float32).reshape(1, H_DIM)
        cv, ci = s4(torch.from_numpy(h_last))
        bg = int(torch.argmax(cv).item())
        pred = bg * 16384 + int(ci[bg].item())
        print(f"CALIB PARITY CHECK (CTX=640): grammar next token = {pred} ({repr(tok.decode([pred]))})", flush=True)
    del s4
    gc.collect()

    for nm, lines in [
        ("calib_s1a_ar32.txt", c1a_32), ("calib_s1a_ar4.txt", c1a_4), ("calib_s1a_ar1.txt", c1a_1),
        ("calib_s1b_ar32.txt", c1b_32), ("calib_s1b_ar4.txt", c1b_4), ("calib_s1b_ar1.txt", c1b_1),
        ("calib_s2_ar32.txt", c2_32), ("calib_s2_ar4.txt", c2_4), ("calib_s2_ar1.txt", c2_1),
        ("calib_s3_ar32.txt", c3_32), ("calib_s3_ar4.txt", c3_4), ("calib_s3_ar1.txt", c3_1),
        ("calib_s4.txt", c4_lines),
    ]:
        with open(os.path.join(OUT_DIR, nm), "w") as f:
            f.write("\n".join(lines) + "\n")
    print("All CTX=640 calibration datasets written cleanly.", flush=True)


def export_kv_shard(stage: str, start_idx: int, end_idx: int, b_file: str | None, ar_only: int = 0):
    lt = json.load(open(CFG_PATH))["text_config"]["layer_types"]
    n_l = end_idx - start_idx
    in_names = ["hidden_in", "ple_in", "mask", "cos_s", "sin_s", "cos_f", "sin_f"] + [f"{kv}_{i}" for i in range(start_idx, end_idx) for kv in ("pk", "pv")]
    out_names = ["hidden_out"] + [f"{kv}_{i}_out" for i in range(start_idx, end_idx) for kv in ("ko", "vo")]
    b_encs = json.load(open(os.path.join(OUT_DIR, b_file))) if (b_file and os.path.exists(os.path.join(OUT_DIR, b_file))) else []

    pairs = [(1, f"{stage}_ar1"), (AR_VERIFY, f"{stage}_ar4"), (AR_PREFILL, f"{stage}_ar32")]
    if ar_only in (1, AR_VERIFY, AR_PREFILL):
        pairs = [(ar, tag) for ar, tag in pairs if ar == ar_only]
    for ar, tag in pairs:
        sf = safe_open(ST_PATH, framework="pt", device="cpu")
        mod = ShardKVModule(sf, lt, start_idx, end_idx, ar).eval()
        del sf
        dummy = (
            torch.zeros(ar, H_DIM), torch.zeros(ar, n_l * PLE_DIM),
            torch.zeros(1, ar, MAX_PAST + ar),
            torch.zeros(ar, 128), torch.zeros(ar, 128),
            torch.zeros(ar, 64), torch.zeros(ar, 64),
            *[torch.zeros(1, MAX_PAST, 256 if lt[i] == "sliding_attention" else 512) for i in range(start_idx, end_idx) for _ in (0, 1)],
        )
        op = os.path.join(OUT_DIR, f"{tag}.onnx")
        print(f"Exporting {op}...", flush=True)
        with torch.no_grad():
            torch.onnx.export(mod, dummy, op, input_names=in_names, output_names=out_names, opset_version=14, do_constant_folding=True, dynamo=False)
        del mod, dummy
        gc.collect()
        ov = build_base_ov_v2(op, is_shard4=False, boundary_in_v2=b_encs)
        json.dump(ov, open(os.path.join(OUT_DIR, f"{tag}_base_ov.json"), "w"))
        del ov
        gc.collect()


def export_shared_shard(shard_num: int, ar_only: int = 0):
    start_idx, end_idx = (15, 25) if shard_num == 2 else (25, 35)
    lt = json.load(open(CFG_PATH))["text_config"]["layer_types"]
    in_names = ["hidden_in", "ple_in", "mask", "cos_s", "sin_s", "cos_f", "sin_f",
                "pk13", "pv13", "pk14", "pv14", "ck13", "cv13", "ck14", "cv14"]
    out_names = ["hidden_out"]
    b_path = os.path.join(OUT_DIR, f"s{shard_num}_boundary_in.json")
    b_encs = json.load(open(b_path)) if os.path.exists(b_path) else []

    pairs = [(1, f"shard{shard_num}_ar1"), (AR_VERIFY, f"shard{shard_num}_ar4"), (AR_PREFILL, f"shard{shard_num}_ar32")]
    if ar_only in (1, AR_VERIFY, AR_PREFILL):
        pairs = [(ar, tag) for ar, tag in pairs if ar == ar_only]
    for ar, tag in pairs:
        sf = safe_open(ST_PATH, framework="pt", device="cpu")
        mod = ShardSharedKVModule(sf, lt, start_idx, end_idx, ar).eval()
        del sf
        dummy = (
            torch.zeros(ar, H_DIM), torch.zeros(ar, 10 * PLE_DIM),
            torch.zeros(1, ar, MAX_PAST + ar),
            torch.zeros(ar, 128), torch.zeros(ar, 128),
            torch.zeros(ar, 64), torch.zeros(ar, 64),
            torch.zeros(1, MAX_PAST, 256), torch.zeros(1, MAX_PAST, 256),
            torch.zeros(1, MAX_PAST, 512), torch.zeros(1, MAX_PAST, 512),
            torch.zeros(1, ar, 256), torch.zeros(1, ar, 256),
            torch.zeros(1, ar, 512), torch.zeros(1, ar, 512),
        )
        op = os.path.join(OUT_DIR, f"{tag}.onnx")
        print(f"Exporting {op}...", flush=True)
        with torch.no_grad():
            torch.onnx.export(mod, dummy, op, input_names=in_names, output_names=out_names, opset_version=14, do_constant_folding=True, dynamo=False)
        del mod, dummy
        gc.collect()
        ov = build_base_ov_v2(op, is_shard4=False, boundary_in_v2=b_encs)
        json.dump(ov, open(os.path.join(OUT_DIR, f"{tag}_base_ov.json"), "w"))
        del ov
        gc.collect()


def export_shard4():
    sf = safe_open(ST_PATH, framework="pt", device="cpu")
    b_path = os.path.join(OUT_DIR, "s4_boundary_in.json")
    b_encs = json.load(open(b_path)) if os.path.exists(b_path) else []
    mod = Shard4ArgMax(sf).eval()
    del sf
    op = os.path.join(OUT_DIR, "shard4_argmax.onnx")
    print(f"Exporting {op}...", flush=True)
    with torch.no_grad():
        torch.onnx.export(mod, (torch.zeros(1, H_DIM),), op, input_names=["hidden_in"], output_names=["chunk_vals", "chunk_idx"], opset_version=14, do_constant_folding=True, dynamo=False)
    del mod
    gc.collect()
    ov = build_base_ov_v2(op, is_shard4=True, boundary_in_v2=b_encs)
    json.dump(ov, open(os.path.join(OUT_DIR, "shard4_argmax_base_ov.json"), "w"))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["calib", "shard1a", "shard1b", "shard2", "shard3", "shard4"])
    ap.add_argument("--ar", type=int, default=0, choices=[0, 1, 4, 32])
    args = ap.parse_args()
    if args.stage == "calib": run_calib()
    elif args.stage == "shard1a": export_kv_shard("shard1a", 0, 8, None, args.ar)
    elif args.stage == "shard1b": export_kv_shard("shard1b", 8, 15, "s1b_boundary_in.json", args.ar)
    elif args.stage == "shard2": export_shared_shard(2, args.ar)
    elif args.stage == "shard3": export_shared_shard(3, args.ar)
    elif args.stage == "shard4": export_shard4()


if __name__ == "__main__":
    main()
