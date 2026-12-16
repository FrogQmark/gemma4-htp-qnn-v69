#!/usr/bin/env python3
"""Low-RAM (<1.5 GB) 5-layer Gemma 4 E2B QAT test with Unfolded ScaledRMSNorm (no SpinQuant Q)."""

import json, math, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

SNAP = r"G:\moto_temp\g4_qat_snap"
ST_PATH = os.path.join(SNAP, "model.safetensors")
CFG_PATH = os.path.join(SNAP, "config.json")
D = r"E:\moto_temp\qnn_tmp\scout_g4_qat5"
MAX_PAST = 256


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
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


class CleanG4Layer(nn.Module):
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

        self.q_proj = conv1x1(sf.get_tensor(p + "self_attn.q_proj.weight").float())
        self.o_proj = conv1x1(sf.get_tensor(p + "self_attn.o_proj.weight").float())
        self.q_norm = ScaledRMSNorm(sf.get_tensor(p + "self_attn.q_norm.weight"), 1e-6)

        if not is_kv_shared:
            self.k_proj = conv1x1(sf.get_tensor(p + "self_attn.k_proj.weight").float())
            self.v_proj = conv1x1(sf.get_tensor(p + "self_attn.v_proj.weight").float())
            self.k_norm = ScaledRMSNorm(sf.get_tensor(p + "self_attn.k_norm.weight"), 1e-6)
            self.v_rms = UnitRMSNorm(1e-6)

        self.gate_proj = conv1x1(sf.get_tensor(p + "mlp.gate_proj.weight").float())
        self.up_proj = conv1x1(sf.get_tensor(p + "mlp.up_proj.weight").float())
        self.down_proj = conv1x1(sf.get_tensor(p + "mlp.down_proj.weight").float())
        self.ple_gate = conv1x1(sf.get_tensor(p + "per_layer_input_gate.weight").float())
        self.ple_proj = conv1x1(sf.get_tensor(p + "per_layer_projection.weight").float())

    def forward(self, h, ple_i, mask, cos, sin, past_k, past_v, ar: int):
        # h: [ar, 1536], ple_i: [1, 256, 1, ar]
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
        ff = self.down_proj(gelu_tanh(self.gate_proj(fi)) * self.up_proj(fi)).view(1536, ar).t()
        h = res + self.pff_norm(ff)

        res = h
        pg = gelu_tanh(self.ple_gate(h.t().view(1, 1536, 1, ar))) * ple_i
        h = (res + self.pple_norm(self.ple_proj(pg).view(1536, ar).t())) * self.layer_scalar
        return h, k_ret, v_ret


class Mini5Clean(nn.Module):
    def __init__(self, sf, lt):
        super().__init__()
        self.layers = nn.ModuleList([CleanG4Layer(sf, i, lt[i] == "sliding_attention", False) for i in range(5)])

    def forward(self, hidden, ple_2d, mask_s, mask_f, cos_s, sin_s, cos_f, sin_f, *past_kv):
        # ple_2d: [ar, 5*256] -> convert cleanly inside graph!
        ple4 = ple_2d.t().view(1, 5 * 256, 1, 1)
        out_kv = []
        for idx, layer in enumerate(self.layers):
            m = mask_s if layer.is_sliding else mask_f
            c = cos_s if layer.is_sliding else cos_f
            s = sin_s if layer.is_sliding else sin_f
            ple_i = ple4[:, idx * 256 : (idx + 1) * 256, :, :]
            hidden, ko, vo = layer(hidden, ple_i, m, c, s, past_kv[2 * idx], past_kv[2 * idx + 1], ar=1)
            out_kv.extend([ko, vo])
        return (hidden, *out_kv)


def main():
    os.makedirs(D, exist_ok=True)
    with open(CFG_PATH) as f:
        lt = json.load(f)["text_config"]["layer_types"]
    sf = safe_open(ST_PATH, framework="pt", device="cpu")
    emb_s = sf.get_slice("model.language_model.embed_tokens.weight")
    ple_s = sf.get_slice("model.language_model.embed_tokens_per_layer.weight")
    pm_proj = sf.get_tensor("model.language_model.per_layer_model_projection.weight").float()
    pm_norm = sf.get_tensor("model.language_model.per_layer_projection_norm.weight").float()
    m5 = Mini5Clean(sf, lt).eval()

    tok = AutoTokenizer.from_pretrained(SNAP)
    p = tok.apply_chat_template([{"role": "user", "content": "What is 2+2? And explain briefly why the sky is blue."}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok.encode(p, add_special_tokens=False)

    pos = torch.arange(MAX_PAST, dtype=torch.float32)
    inv_s = 1.0 / (10000.0 ** (torch.arange(0, 256, 2, dtype=torch.float32) / 256.0))
    fr_s = pos[:, None] * inv_s[None, :]
    cos_s_all, sin_s_all = fr_s.cos(), fr_s.sin()
    inv_f = 1.0 / (1000000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 512.0))
    fr_f = pos[:, None] * inv_f[None, :]
    cos_f_all, sin_f_all = fr_f.cos(), fr_f.sin()

    past_kv = [torch.zeros(1, MAX_PAST, 256 if lt[i] == "sliding_attention" else 512) for i in range(5) for _ in (0, 1)]
    in_names = ["hidden_in", "ple_in", "mask_s", "mask_f", "cos_s", "sin_s", "cos_f", "sin_f"] + [f"{kv}_{i}" for i in range(5) for kv in ("pk", "pv")]
    cal_lines = []
    os.makedirs(os.path.join(D, "cal"), exist_ok=True)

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
                ms[0, 0, :step] = 0.0
                mf[0, 0, :step] = 0.0
            ms[0, 0, MAX_PAST] = 0.0
            mf[0, 0, MAX_PAST] = 0.0
            in_vals = [emb, ple_2d, ms, mf, cos_s_all[step:step+1], sin_s_all[step:step+1], cos_f_all[step:step+1], sin_f_all[step:step+1], *past_kv]

            sd = os.path.join(D, "cal", f"s{step}")
            os.makedirs(sd, exist_ok=True)
            named_paths = []
            for nm, val in zip(in_names, in_vals):
                fp = os.path.join(sd, f"{nm}.raw")
                val.numpy().astype(np.float32).tofile(fp)
                named_paths.append(f"{nm}:={fp}")
            cal_lines.append(" ".join(named_paths))

            outs = m5(*in_vals)
            for i in range(5):
                past_kv[2 * i][0, step] = outs[1 + 2 * i][0, 0]
                past_kv[2 * i + 1][0, step] = outs[2 + 2 * i][0, 0]
            if step == 0:
                outs[0].numpy().astype(np.float32).tofile(os.path.join(D, "ref_s0.raw"))
            if step == len(ids) - 1:
                outs[0].numpy().astype(np.float32).tofile(os.path.join(D, "ref_slast.raw"))

    with open(os.path.join(D, "calib.txt"), "w") as f:
        f.write("\n".join(cal_lines) + "\n")
    out_names = ["hidden_out"] + [f"{kv}_{i}_out" for i in range(5) for kv in ("ko", "vo")]
    torch.onnx.export(m5, tuple(in_vals), os.path.join(D, "m5.onnx"), input_names=in_names, output_names=out_names, opset_version=14, do_constant_folding=True, dynamo=False)

    # Also build W8 overrides for ple_gate/ple_proj params + mask/rope activation overrides!
    import onnx
    om = onnx.load(os.path.join(D, "m5.onnx"), load_external_data=False)
    mask_enc = [{"bitwidth": 16, "is_symmetric": "false", "max": 0.0, "min": -1000.0, "offset": -65535.0, "scale": 1000.0 / 65535.0}]
    rope_enc = [{"bitwidth": 16, "is_symmetric": "false", "max": 1.0, "min": -1.0, "offset": -32768.0, "scale": 2.0 / 65535.0}]
    act_ov = {"mask_s": mask_enc, "mask_f": mask_enc, "cos_s": rope_enc, "sin_s": rope_enc, "cos_f": rope_enc, "sin_f": rope_enc}
    json.dump({"activation_encodings": act_ov, "param_encodings": {}}, open(os.path.join(D, "ov_base.json"), "w"))

    # Save list of ple conv weight names to test mixed W4_big + W8_ple cleanly
    ple_w = []
    for n in om.graph.node:
        if n.op_type == "Conv" and "ple_" in n.name:
            ple_w.append(n.input[1])
    json.dump({"ple_w": ple_w, "n_steps": len(ids)}, open(os.path.join(D, "meta.json"), "w"))
    json.dump({"devices": [{"dsp_arch": "v69"}], "graphs": [{"graph_names": ["m5"], "vtcm_mb": 2, "O": 3}]}, open(os.path.join(D, "ext.json"), "w"))
    json.dump({"backend_extensions": {"shared_library_path": "QnnHtpNetRunExtensions.dll", "config_file_path": os.path.join(D, "ext.json")}}, open(os.path.join(D, "be.json"), "w"))
    print(f"Exported QAT 5-layer Clean model ({len(ids)} steps), {len(ple_w)} ple weights.")


if __name__ == "__main__":
    main()
