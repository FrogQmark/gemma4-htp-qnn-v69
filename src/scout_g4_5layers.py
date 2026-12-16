#!/usr/bin/env python3
"""Test a 5-layer Gemma 4 E2B shard (layers 0..4) + Layer 15 (double-wide MLP) on HTP V69
comparing PyTorch FP32 reference vs W4A16 (per-channel SQNR on big projs, W8 on small/post projs).
"""

import json
import os
import subprocess
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

SNAP = r"G:\moto_temp\hf_cache\hub\models--google--gemma-4-E2B-it\snapshots\4adf15748de9e1a0097b6274cee9c15836c41c37"
ST_PATH = os.path.join(SNAP, "model.safetensors")
CFG_PATH = os.path.join(SNAP, "config.json")
D = r"E:\moto_temp\qnn_tmp\scout_g4_5l"

MAX_PAST = 256  # quick test ctx; final will be 1024


def make_spin_q(dim: int = 1536, seed: int = 42) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((dim, dim), dtype=np.float64)
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    return torch.from_numpy((q * d[None, :]).astype(np.float32))


def conv1x1(w: torch.Tensor) -> nn.Conv2d:
    c = nn.Conv2d(w.shape[1], w.shape[0], kernel_size=1, bias=False)
    c.weight.data.copy_(w.unsqueeze(-1).unsqueeze(-1))
    return c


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
    c = 0.7978845608028654  # sqrt(2/pi)
    return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * x * x * x)))


class Gemma4LayerOpt(nn.Module):
    def __init__(self, sf, idx: int, is_sliding: bool, is_kv_shared: bool, q_mat: torch.Tensor):
        super().__init__()
        p = f"model.language_model.layers.{idx}."
        self.is_sliding = is_sliding
        self.is_kv_shared = is_kv_shared
        self.hd = 256 if is_sliding else 512

        in_nw = sf.get_tensor(p + "input_layernorm.weight").float()
        pa_nw = sf.get_tensor(p + "post_attention_layernorm.weight").float()
        pf_nw = sf.get_tensor(p + "pre_feedforward_layernorm.weight").float()
        pff_nw = sf.get_tensor(p + "post_feedforward_layernorm.weight").float()
        pple_nw = sf.get_tensor(p + "post_per_layer_input_norm.weight").float()
        self.layer_scalar = float(sf.get_tensor(p + "layer_scalar").float().item())

        self.in_rms = UnitRMSNorm(1e-6)
        self.pa_rms = UnitRMSNorm(1e-6)
        self.pf_rms = UnitRMSNorm(1e-6)
        self.pff_rms = UnitRMSNorm(1e-6)
        self.pple_rms = UnitRMSNorm(1e-6)

        # Rotate inputs by Q on residual-reading projections
        qp = sf.get_tensor(p + "self_attn.q_proj.weight").float()
        self.q_proj = conv1x1((qp * in_nw[None, :]) @ q_mat)
        self.o_proj = conv1x1(sf.get_tensor(p + "self_attn.o_proj.weight").float())
        self.q_norm = ScaledRMSNorm(sf.get_tensor(p + "self_attn.q_norm.weight"), 1e-6)
        self.pa_proj = conv1x1(q_mat.t() * pa_nw[None, :])

        if not is_kv_shared:
            kp = sf.get_tensor(p + "self_attn.k_proj.weight").float()
            vp = sf.get_tensor(p + "self_attn.v_proj.weight").float()
            self.k_proj = conv1x1((kp * in_nw[None, :]) @ q_mat)
            self.v_proj = conv1x1((vp * in_nw[None, :]) @ q_mat)
            self.k_norm = ScaledRMSNorm(sf.get_tensor(p + "self_attn.k_norm.weight"), 1e-6)
            self.v_rms = UnitRMSNorm(1e-6)

        gp = sf.get_tensor(p + "mlp.gate_proj.weight").float()
        up = sf.get_tensor(p + "mlp.up_proj.weight").float()
        dp = sf.get_tensor(p + "mlp.down_proj.weight").float()
        self.gate_proj = conv1x1((gp * pf_nw[None, :]) @ q_mat)
        self.up_proj = conv1x1((up * pf_nw[None, :]) @ q_mat)
        self.down_proj = conv1x1(dp)
        self.pff_proj = conv1x1(q_mat.t() * pff_nw[None, :])

        pg = sf.get_tensor(p + "per_layer_input_gate.weight").float()
        pp = sf.get_tensor(p + "per_layer_projection.weight").float()
        self.ple_gate = conv1x1(pg @ q_mat)
        self.ple_proj = conv1x1(pp)
        self.pple_proj = conv1x1(q_mat.t() * pple_nw[None, :])

    def forward(self, h, ple_i, mask, cos, sin, past_k, past_v, ar: int):
        # h: [ar, 1536], ple_i: [1, 256, 1, ar], mask: [1, ar, MAX_PAST+ar]
        # sliding cos/sin: [ar, 128]; full cos/sin: [ar, 64] (proportional 0.25 of 512)
        res = h
        x4 = self.in_rms(h).t().view(1, 1536, 1, ar)
        q = self.q_proj(x4).view(8, self.hd, ar).permute(0, 2, 1)  # [8, ar, hd]
        q = self.q_norm(q).reshape(8 * ar, self.hd)

        if self.is_sliding:
            c2 = torch.cat([cos] * 8, dim=0)
            s2 = torch.cat([sin] * 8, dim=0)
            q1, q2 = torch.split(q, 128, dim=-1)
            q_rope = torch.cat([q1 * c2 - q2 * s2, q2 * c2 + q1 * s2], dim=-1)
        else:
            # hd=512, partial_rotary_factor=0.25 -> rotate [0:64] and [256:320]
            c2 = torch.cat([cos] * 8, dim=0)
            s2 = torch.cat([sin] * 8, dim=0)
            qr1, qp1, qr2, qp2 = torch.split(q, [64, 192, 64, 192], dim=-1)
            q_rope = torch.cat([qr1 * c2 - qr2 * s2, qp1, qr2 * c2 + qr1 * s2, qp2], dim=-1)

        if not self.is_kv_shared:
            k = self.k_norm(self.k_proj(x4).view(self.hd, ar).t())  # [ar, hd]
            if self.is_sliding:
                k1, k2 = torch.split(k, 128, dim=-1)
                k = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
            else:
                kr1, kp1, kr2, kp2 = torch.split(k, [64, 192, 64, 192], dim=-1)
                k = torch.cat([kr1 * cos - kr2 * sin, kp1, kr2 * cos + kr1 * sin, kp2], dim=-1)
            v = self.v_rms(self.v_proj(x4).view(self.hd, ar).t())
            k_full = torch.cat([past_k.squeeze(0), k], dim=0)
            v_full = torch.cat([past_v.squeeze(0), v], dim=0)
            k_ret, v_ret = k.unsqueeze(0), v.unsqueeze(0)
        else:
            k_full, v_full = past_k, past_v  # [MAX_PAST+ar, hd]
            k_ret, v_ret = None, None

        m2d = torch.cat([mask.squeeze(0)] * 8, dim=0)
        scores = torch.matmul(q_rope, k_full.transpose(0, 1)) + m2d  # scaling=1.0!
        probs = F.softmax(scores, dim=-1)
        ao = torch.matmul(probs, v_full).view(8, ar, self.hd)
        o_in = ao.permute(0, 2, 1).reshape(1, 8 * self.hd, 1, ar)
        o = self.o_proj(o_in).view(1536, ar).t()
        o_n = self.pa_rms(o).t().view(1, 1536, 1, ar)
        h = res + self.pa_proj(o_n).view(1536, ar).t()

        res = h
        ff_in = self.pf_rms(h).t().view(1, 1536, 1, ar)
        ff = self.down_proj(gelu_tanh(self.gate_proj(ff_in)) * self.up_proj(ff_in)).view(1536, ar).t()
        ff_n = self.pff_rms(ff).t().view(1, 1536, 1, ar)
        h = res + self.pff_proj(ff_n).view(1536, ar).t()

        res = h
        h4 = h.t().view(1, 1536, 1, ar)
        pg = gelu_tanh(self.ple_gate(h4)) * ple_i
        pp = self.ple_proj(pg).view(1536, ar).t()
        pp_n = self.pple_rms(pp).t().view(1, 1536, 1, ar)
        h = res + self.pple_proj(pp_n).view(1536, ar).t()

        h = h * self.layer_scalar
        return h, k_ret, v_ret


class Mini5(nn.Module):
    def __init__(self, sf, layer_types, q_mat):
        super().__init__()
        self.layers = nn.ModuleList([
            Gemma4LayerOpt(sf, i, layer_types[i] == "sliding_attention", False, q_mat)
            for i in range(5)
        ])

    def forward(self, hidden, ple_in, mask_s, mask_f, cos_s, sin_s, cos_f, sin_f, *past_kv):
        out_kv = []
        for idx, layer in enumerate(self.layers):
            m = mask_s if layer.is_sliding else mask_f
            c = cos_s if layer.is_sliding else cos_f
            s = sin_s if layer.is_sliding else sin_f
            ple_i = ple_in[:, idx * 256 : (idx + 1) * 256, :, :]
            hidden, ko, vo = layer(hidden, ple_i, m, c, s, past_kv[2 * idx], past_kv[2 * idx + 1], ar=1)
            out_kv.extend([ko, vo])
        return (hidden, *out_kv)


def main():
    os.makedirs(D, exist_ok=True)
    with open(CFG_PATH, "r") as f:
        cfg = json.load(f)["text_config"]
    lt = cfg["layer_types"]
    q_mat = make_spin_q(1536, 42)
    sf = safe_open(ST_PATH, framework="pt", device="cpu")
    emb_s = sf.get_slice("model.language_model.embed_tokens.weight")
    ple_s = sf.get_slice("model.language_model.embed_tokens_per_layer.weight")
    pm_proj = sf.get_tensor("model.language_model.per_layer_model_projection.weight").float()
    pm_norm = sf.get_tensor("model.language_model.per_layer_projection_norm.weight").float()

    m5 = Mini5(sf, lt, q_mat).eval()

    # Build 16 calibration steps from real tokens
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP)
    p = tok.apply_chat_template([{"role": "user", "content": "What is 2+2? And explain briefly why the sky is blue."}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok.encode(p, add_special_tokens=False)

    # Build 128-dim cos/sin for sliding (half of 256) and 64-dim for full (half of 128 rotated)
    pos = torch.arange(MAX_PAST, dtype=torch.float32)
    inv_s = 1.0 / (10000.0 ** (torch.arange(0, 256, 2, dtype=torch.float32) / 256.0))
    fr_s = pos[:, None] * inv_s[None, :]
    cos_s_all = fr_s.cos()  # [MAX_PAST, 128]
    sin_s_all = fr_s.sin()  # [MAX_PAST, 128]

    inv_f = 1.0 / (1000000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 512.0))
    fr_f = pos[:, None] * inv_f[None, :]
    cos_f_all = fr_f.cos()  # [MAX_PAST, 64]
    sin_f_all = fr_f.sin()  # [MAX_PAST, 64]

    past_kv = [
        torch.zeros(1, MAX_PAST, 256 if lt[i] == "sliding_attention" else 512)
        for i in range(5) for _ in (0, 1)
    ]

    cal_lines = []
    os.makedirs(os.path.join(D, "cal"), exist_ok=True)
    with torch.no_grad():
        for step, tid in enumerate(ids):
            emb = emb_s[int(tid)].float().unsqueeze(0) * math.sqrt(1536)
            h_in = emb @ q_mat  # [1, 1536] rotated
            ple_tok = (ple_s[int(tid)].float() * math.sqrt(256)).view(35, 256)
            ple_ctx = (emb @ pm_proj.t()) * (1536 ** -0.5)
            ple_ctx = (ple_ctx.view(35, 256) * torch.rsqrt((ple_ctx.view(35, 256) ** 2).mean(-1, keepdim=True) + 1e-6)) * pm_norm
            ple_all = ((ple_ctx + ple_tok) * (2.0 ** -0.5))[:5].reshape(1, 5 * 256, 1, 1)

            ms = torch.full((1, 1, MAX_PAST + 1), -1000.0)
            mf = torch.full((1, 1, MAX_PAST + 1), -1000.0)
            if step > 0:
                ms[0, 0, :step] = 0.0
                mf[0, 0, :step] = 0.0
            ms[0, 0, MAX_PAST] = 0.0
            mf[0, 0, MAX_PAST] = 0.0
            cs = cos_s_all[step : step + 1]
            ss = sin_s_all[step : step + 1]
            cf = cos_f_all[step : step + 1]
            sf_t = sin_f_all[step : step + 1]

            in_names = ["hidden_in", "ple_in", "mask_s", "mask_f", "cos_s", "sin_s", "cos_f", "sin_f"]
            in_vals = [h_in, ple_all, ms, mf, cs, ss, cf, sf_t]
            for i in range(5):
                in_names.extend([f"pk_{i}", f"pv_{i}"])
                in_vals.extend([past_kv[2 * i], past_kv[2 * i + 1]])

            sd = os.path.join(D, "cal", f"s{step}")
            os.makedirs(sd, exist_ok=True)
            paths = []
            for nm, val in zip(in_names, in_vals):
                fp = os.path.join(sd, f"{nm}.raw")
                val.numpy().astype(np.float32).tofile(fp)
                paths.append(fp)
            cal_lines.append(" ".join(paths))

            outs = m5(*in_vals)
            h_ref = outs[0]
            for i in range(5):
                past_kv[2 * i][0, step] = outs[1 + 2 * i][0, 0]
                past_kv[2 * i + 1][0, step] = outs[2 + 2 * i][0, 0]

            if step == 0:
                h_ref.numpy().astype(np.float32).tofile(os.path.join(D, "h_ref_s0.raw"))
            if step == len(ids) - 1:
                h_ref.numpy().astype(np.float32).tofile(os.path.join(D, "h_ref_last.raw"))
                last_paths = paths

    with open(os.path.join(D, "calib.txt"), "w") as f:
        f.write("\n".join(cal_lines) + "\n")
    with open(os.path.join(D, "last.txt"), "w") as f:
        f.write(" ".join(last_paths) + "\n")

    # Export ONNX
    out_names = ["hidden_out"] + [f"{kv}_{i}_out" for i in range(5) for kv in ("ko", "vo")]
    torch.onnx.export(
        m5,
        tuple(in_vals),
        os.path.join(D, "m5.onnx"),
        input_names=in_names,
        output_names=out_names,
        opset_version=14,
        do_constant_folding=True,
        dynamo=False,
    )

    # Keep small/sensitive ops (ple_gate, ple_proj, pa_proj, pff_proj, pple_proj, q_norm/k_norm) in W8!
    import onnx
    om = onnx.load(os.path.join(D, "m5.onnx"))
    w8_names = []
    for n in om.graph.node:
        if n.op_type == "Conv" and any(k in n.name for k in ("ple_", "pa_proj", "pff_proj", "pple_proj")):
            w8_names.append(n.input[1])
    print(f"m5 exported ({len(ids)} cal steps). Found {len(w8_names)} Conv weights kept in W8; big projs in W4 PER_CHANNEL SQNR.")
    json.dump({"w8_names": w8_names}, open(os.path.join(D, "meta.json"), "w"))


if __name__ == "__main__":
    import math
    main()
