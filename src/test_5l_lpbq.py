#!/usr/bin/env python3
"""Test 5-layer QAT Gemma 4 E2B with LPBQ W4 (block_size=32, 768-tiled) + W8 tiny ops, AR=1 + AR=32 weight-shared on V69."""

import json, math, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

sys.path.insert(0, r"G:\moto_temp\qnn_llm\src")
import scout_g4_qat_5l as s5

D = r"E:\moto_temp\qnn_tmp\scout_g4_qat5_lpbq"
MAX_PAST = 256
TILE = 768


def split_sizes(dim: int, max_tile: int = TILE) -> list[int]:
    if dim <= max_tile:
        return [dim]
    out = []
    rem = dim
    while rem > 0:
        t = min(max_tile, rem)
        # Ensure divisible by 32 for LPBQ block_size=32
        assert t % 32 == 0
        out.append(t)
        rem -= t
    return out


class TiledConvOut(nn.Module):
    """Splits output channels when oc * ic > 1.2M weights to stay <2MB VTCM under LPBQ."""
    def __init__(self, w: torch.Tensor):
        super().__init__()
        oc, ic = w.shape
        if oc * ic <= 1_200_000:
            sizes = [oc]
        else:
            sizes = split_sizes(oc, TILE)
        self.convs = nn.ModuleList()
        off = 0
        for sz in sizes:
            self.convs.append(s5.conv1x1(w[off:off+sz]))
            off += sz

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.convs) == 1:
            return self.convs[0](x)
        return torch.cat([c(x) for c in self.convs], dim=1)


class TiledConvIn(nn.Module):
    """Splits input channels when oc * ic > 1.2M weights to stay <2MB VTCM under LPBQ."""
    def __init__(self, w: torch.Tensor):
        super().__init__()
        oc, ic = w.shape
        if oc * ic <= 1_200_000:
            self.sizes = [ic]
        else:
            self.sizes = split_sizes(ic, TILE)
        self.convs = nn.ModuleList()
        off = 0
        for sz in self.sizes:
            self.convs.append(s5.conv1x1(w[:, off:off+sz]))
            off += sz

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.convs) == 1:
            return self.convs[0](x)
        xs = torch.split(x, self.sizes, dim=1)
        out = self.convs[0](xs[0])
        for xi, ci in zip(xs[1:], self.convs[1:]):
            out = out + ci(xi)
        return out


class CleanG4LPBQLayer(nn.Module):
    def __init__(self, sf, idx: int, is_sliding: bool, is_kv_shared: bool):
        super().__init__()
        p = f"model.language_model.layers.{idx}."
        self.is_sliding = is_sliding
        self.is_kv_shared = is_kv_shared
        self.hd = 256 if is_sliding else 512

        self.in_norm = s5.ScaledRMSNorm(sf.get_tensor(p + "input_layernorm.weight"), 1e-6)
        self.pa_norm = s5.ScaledRMSNorm(sf.get_tensor(p + "post_attention_layernorm.weight"), 1e-6)
        self.pf_norm = s5.ScaledRMSNorm(sf.get_tensor(p + "pre_feedforward_layernorm.weight"), 1e-6)
        self.pff_norm = s5.ScaledRMSNorm(sf.get_tensor(p + "post_feedforward_layernorm.weight"), 1e-6)
        self.pple_norm = s5.ScaledRMSNorm(sf.get_tensor(p + "post_per_layer_input_norm.weight"), 1e-6)
        self.layer_scalar = float(sf.get_tensor(p + "layer_scalar").float().item())

        self.q_proj = TiledConvOut(sf.get_tensor(p + "self_attn.q_proj.weight").float())
        self.o_proj = TiledConvIn(sf.get_tensor(p + "self_attn.o_proj.weight").float())
        self.q_norm = s5.ScaledRMSNorm(sf.get_tensor(p + "self_attn.q_norm.weight"), 1e-6)

        if not is_kv_shared:
            self.k_proj = s5.conv1x1(sf.get_tensor(p + "self_attn.k_proj.weight").float())
            self.v_proj = s5.conv1x1(sf.get_tensor(p + "self_attn.v_proj.weight").float())
            self.k_norm = s5.ScaledRMSNorm(sf.get_tensor(p + "self_attn.k_norm.weight"), 1e-6)
            self.v_rms = s5.UnitRMSNorm(1e-6)

        self.gate_proj = TiledConvOut(sf.get_tensor(p + "mlp.gate_proj.weight").float())
        self.up_proj = TiledConvOut(sf.get_tensor(p + "mlp.up_proj.weight").float())
        self.down_proj = TiledConvIn(sf.get_tensor(p + "mlp.down_proj.weight").float())
        self.ple_gate = s5.conv1x1(sf.get_tensor(p + "per_layer_input_gate.weight").float())
        self.ple_proj = s5.conv1x1(sf.get_tensor(p + "per_layer_projection.weight").float())

    def forward(self, h, ple_i, mask, cos, sin, past_k, past_v, ar: int):
        res = h
        x4 = self.in_norm(h).t().view(1, 1536, 1, ar)
        q = self.q_norm(self.q_proj(x4).view(8, self.hd, ar).permute(0, 2, 1)).reshape(8 * ar, self.hd)

        c2, s2 = torch.cat([cos] * 8, dim=0), torch.cat([sin] * 8, dim=0)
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
            k_full = torch.cat([past_k.squeeze(0), k], dim=0)
            v_full = torch.cat([past_v.squeeze(0), v], dim=0)
            k_ret, v_ret = k.unsqueeze(0), v.unsqueeze(0)
        else:
            k_full, v_full = past_k, past_v
            k_ret, v_ret = None, None

        m2d = torch.cat([mask.squeeze(0)] * 8, dim=0)
        scores = torch.matmul(q_rope, k_full.transpose(0, 1)) + m2d
        probs = F.softmax(scores, dim=-1)
        ao = torch.matmul(probs, v_full).view(8, ar, self.hd)
        o_in = ao.permute(0, 2, 1).reshape(1, 8 * self.hd, 1, ar)
        h = res + self.pa_norm(self.o_proj(o_in).view(1536, ar).t())

        res = h
        fi = self.pf_norm(h).t().view(1, 1536, 1, ar)
        ff = self.down_proj(s5.gelu_tanh(self.gate_proj(fi)) * self.up_proj(fi)).view(1536, ar).t()
        h = res + self.pff_norm(ff)

        res = h
        pg = s5.gelu_tanh(self.ple_gate(h.t().view(1, 1536, 1, ar))) * ple_i
        h = (res + self.pple_norm(self.ple_proj(pg).view(1536, ar).t())) * self.layer_scalar
        return h, k_ret, v_ret


class Mini5LPBQ(nn.Module):
    def __init__(self, sf, lt, ar: int):
        super().__init__()
        self.ar = ar
        self.layers = nn.ModuleList([CleanG4LPBQLayer(sf, i, lt[i] == "sliding_attention", False) for i in range(5)])

    def forward(self, hidden, ple_2d, mask_s, mask_f, cos_s, sin_s, cos_f, sin_f, *past_kv):
        ple4 = ple_2d.t().view(1, 5 * 256, 1, self.ar)
        out_kv = []
        for idx, layer in enumerate(self.layers):
            m = mask_s if layer.is_sliding else mask_f
            c = cos_s if layer.is_sliding else cos_f
            s = sin_s if layer.is_sliding else sin_f
            ple_i = ple4[:, idx * 256 : (idx + 1) * 256, :, :]
            hidden, ko, vo = layer(hidden, ple_i, m, c, s, past_kv[2 * idx], past_kv[2 * idx + 1], ar=self.ar)
            out_kv.extend([ko, vo])
        return (hidden, *out_kv)


def build_lpbq_overrides(onnx_path: str, act_encs_v2: list[dict]) -> dict:
    import onnx
    om = onnx.load(onnx_path)
    inits = {i.name: onnx.numpy_helper.to_array(i) for i in om.graph.initializer}
    p_encs = []
    # Apply LPBQ to q_proj, o_proj, gate_proj, up_proj, down_proj (NOT k_proj, v_proj, ple_gate, ple_proj -> those stay W8!)
    for n in om.graph.node:
        if n.op_type == "Conv" and any(t in n.name for t in ("q_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
            wn = n.input[1]
            arr = inits[wn]
            oc, ic = arr.shape[0], arr.shape[1]
            w2 = arr.reshape(oc, ic)
            wb = w2.reshape(oc, ic // 32, 32)
            b_req = np.maximum(np.abs(wb).max(axis=2) / 7.0, 1e-8)
            ch_sc = np.maximum(b_req.max(axis=1) / 15.0, 1e-10)
            isc = np.clip(np.ceil(b_req / ch_sc[:, None]), 1, 15).astype(int)
            p_encs.append({
                "name": wn, "bw": 8, "compressed_bw": 4, "is_sym": True, "dtype": "int",
                "enc_type": "LPBQ", "block_size": 32,
                "scale": ch_sc.astype(float).tolist(),
                "offset": [-8] * oc,
                "per_block_int_scale": isc.reshape(-1).tolist(),
            })
    return {"version": "1.0.0", "activation_encodings": act_encs_v2, "param_encodings": p_encs}


def main():
    os.makedirs(D, exist_ok=True)
    with open(s5.CFG_PATH) as f:
        lt = json.load(f)["text_config"]["layer_types"]
    sf = safe_open(s5.ST_PATH, framework="pt", device="cpu")
    emb_s = sf.get_slice("model.language_model.embed_tokens.weight")
    ple_s = sf.get_slice("model.language_model.embed_tokens_per_layer.weight")
    pm_proj = sf.get_tensor("model.language_model.per_layer_model_projection.weight").float()
    pm_norm = sf.get_tensor("model.language_model.per_layer_projection_norm.weight").float()

    m_ar1 = Mini5LPBQ(sf, lt, 1).eval()
    m_ar32 = Mini5LPBQ(sf, lt, 32).eval()

    tok = AutoTokenizer.from_pretrained(s5.SNAP)
    p = tok.apply_chat_template([{"role": "user", "content": "Fix grammar: me and sarah went to the doctor yesterday she sayd i gotta take xrays"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok.encode(p, add_special_tokens=False)

    pos = torch.arange(MAX_PAST, dtype=torch.float32)
    inv_s = 1.0 / (10000.0 ** (torch.arange(0, 256, 2, dtype=torch.float32) / 256.0))
    cos_s_all, sin_s_all = (pos[:, None] * inv_s[None, :]).cos(), (pos[:, None] * inv_s[None, :]).sin()
    inv_f = 1.0 / (1000000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 512.0))
    cos_f_all, sin_f_all = (pos[:, None] * inv_f[None, :]).cos(), (pos[:, None] * inv_f[None, :]).sin()

    in_names = ["hidden_in", "ple_in", "mask_s", "mask_f", "cos_s", "sin_s", "cos_f", "sin_f"] + [f"{kv}_{i}" for i in range(5) for kv in ("pk", "pv")]
    out_names = ["hidden_out"] + [f"{kv}_{i}_out" for i in range(5) for kv in ("ko", "vo")]

    # AR=1 calibration (31 steps)
    past_kv = [torch.zeros(1, MAX_PAST, 256 if lt[i] == "sliding_attention" else 512) for i in range(5) for _ in (0, 1)]
    cal1_lines = []
    os.makedirs(rf"{D}\c1", exist_ok=True)
    with torch.no_grad():
        for step, tid in enumerate(ids):
            emb = emb_s[int(tid)].float().unsqueeze(0) * math.sqrt(1536)
            ple_tok = (ple_s[int(tid)].float() * math.sqrt(256)).view(35, 256)
            ple_ctx = (emb @ pm_proj.t()) * (1536 ** -0.5)
            ple_ctx = (ple_ctx.view(35, 256) * torch.rsqrt((ple_ctx.view(35, 256) ** 2).mean(-1, keepdim=True) + 1e-6)) * pm_norm
            ple_2d = ((ple_ctx + ple_tok) * (2.0 ** -0.5))[:5].reshape(1, 5 * 256)
            ms = torch.full((1, 1, MAX_PAST + 1), -1000.0)
            mf = torch.full((1, 1, MAX_PAST + 1), -1000.0)
            if step > 0:
                ms[0, 0, :step] = 0.0; mf[0, 0, :step] = 0.0
            ms[0, 0, MAX_PAST] = 0.0; mf[0, 0, MAX_PAST] = 0.0
            v1 = [emb, ple_2d, ms, mf, cos_s_all[step:step+1], sin_s_all[step:step+1], cos_f_all[step:step+1], sin_f_all[step:step+1], *past_kv]
            sd = rf"{D}\c1\s{step}"; os.makedirs(sd, exist_ok=True)
            np_list = []
            for nm, val in zip(in_names, v1):
                fp = rf"{sd}\{nm}.raw"; val.numpy().astype(np.float32).tofile(fp); np_list.append(f"{nm}:={fp}")
            cal1_lines.append(" ".join(np_list))
            outs = m_ar1(*v1)
            for i in range(5):
                past_kv[2 * i][0, step] = outs[1 + 2 * i][0, 0]
                past_kv[2 * i + 1][0, step] = outs[2 + 2 * i][0, 0]
            if step == len(ids) - 1:
                outs[0].numpy().astype(np.float32).tofile(rf"{D}\ref_ar1_last.raw")
                outs[1 + 2*4].numpy().astype(np.float32).tofile(rf"{D}\ref_ar1_ko4.raw")
                outs[2 + 2*4].numpy().astype(np.float32).tofile(rf"{D}\ref_ar1_vo4.raw")
    open(rf"{D}\cal1.txt", "w").write("\n".join(cal1_lines) + "\n")

    # AR=32 calibration (2 chunks: empty past at pos=0..31 + populated past at pos=32..63)
    os.makedirs(rf"{D}\c32", exist_ok=True)
    cal32_lines = []
    past_32 = [torch.zeros(1, MAX_PAST, 256 if lt[i] == "sliding_attention" else 512) for i in range(5) for _ in (0, 1)]
    ids_pad = ids + [ids[-1]] * (32 - len(ids))
    with torch.no_grad():
        for chunk in range(2):
            cids = ids_pad if chunk == 0 else (ids_pad[::-1])
            p0 = chunk * 32
            emb = torch.stack([emb_s[int(t)].float() for t in cids], 0) * math.sqrt(1536)
            ple_tok = (torch.stack([ple_s[int(t)].float() for t in cids], 0) * math.sqrt(256)).view(32, 35, 256)
            ple_ctx = (emb @ pm_proj.t()) * (1536 ** -0.5)
            ple_ctx = (ple_ctx.view(32, 35, 256) * torch.rsqrt((ple_ctx.view(32, 35, 256) ** 2).mean(-1, keepdim=True) + 1e-6)) * pm_norm
            ple_2d = ((ple_ctx + ple_tok) * (2.0 ** -0.5))[:, :5, :].reshape(32, 5 * 256)
            ms = torch.full((1, 32, MAX_PAST + 32), -1000.0)
            mf = torch.full((1, 32, MAX_PAST + 32), -1000.0)
            for r in range(32):
                if p0 > 0:
                    ms[0, r, :p0] = 0.0; mf[0, r, :p0] = 0.0
                ms[0, r, MAX_PAST:MAX_PAST+r+1] = 0.0; mf[0, r, MAX_PAST:MAX_PAST+r+1] = 0.0
            v32 = [emb, ple_2d, ms, mf, cos_s_all[p0:p0+32], sin_s_all[p0:p0+32], cos_f_all[p0:p0+32], sin_f_all[p0:p0+32], *past_32]
            sd = rf"{D}\c32\c{chunk}"; os.makedirs(sd, exist_ok=True)
            np_list = []
            for nm, val in zip(in_names, v32):
                fp = rf"{sd}\{nm}.raw"; val.numpy().astype(np.float32).tofile(fp); np_list.append(f"{nm}:={fp}")
            cal32_lines.append(" ".join(np_list))
            outs32 = m_ar32(*v32)
            for i in range(5):
                past_32[2*i][0, p0:p0+32] = outs32[1 + 2*i][0]
                past_32[2*i+1][0, p0:p0+32] = outs32[2 + 2*i][0]
            if chunk == 0:
                outs32[0].numpy().astype(np.float32).tofile(rf"{D}\ref_ar32_c0.raw")
    open(rf"{D}\cal32.txt", "w").write("\n".join(cal32_lines) + "\n")

    torch.onnx.export(m_ar1, tuple(v1), rf"{D}\g_ar1.onnx", input_names=in_names, output_names=out_names, opset_version=14, do_constant_folding=True, dynamo=False)
    torch.onnx.export(m_ar32, tuple(v32), rf"{D}\g_ar32.onnx", input_names=in_names, output_names=out_names, opset_version=14, do_constant_folding=True, dynamo=False)

    act_v2 = [
        {"name": "mask_s", "bw": 16, "dtype": "int", "is_sym": False, "enc_type": "PER_TENSOR", "scale": [1000.0/65535.0], "offset": [-65535.0]},
        {"name": "mask_f", "bw": 16, "dtype": "int", "is_sym": False, "enc_type": "PER_TENSOR", "scale": [1000.0/65535.0], "offset": [-65535.0]},
    ]
    for nm in ("cos_s", "sin_s", "cos_f", "sin_f"):
        act_v2.append({"name": nm, "bw": 16, "dtype": "int", "is_sym": False, "enc_type": "PER_TENSOR", "scale": [2.0/65535.0], "offset": [-32768.0]})

    for t in ("g_ar1", "g_ar32"):
        ov = build_lpbq_overrides(rf"{D}\{t}.onnx", act_v2)
        json.dump(ov, open(rf"{D}\{t}_ov.json", "w"))
        print(f"Built {t} LPBQ overrides: {len(ov['param_encodings'])} LPBQ tensors.")

    json.dump({"devices": [{"dsp_arch": "v69"}], "graphs": [{"graph_names": ["g_ar1", "g_ar32"], "vtcm_mb": 2, "O": 3}], "context": {"weight_sharing_enabled": True}}, open(rf"{D}\ext.json", "w"))
    json.dump({"backend_extensions": {"shared_library_path": "QnnHtpNetRunExtensions.dll", "config_file_path": rf"{D}\ext.json"}}, open(rf"{D}\be.json", "w"))


if __name__ == "__main__":
    main()
