#!/usr/bin/env python3
"""Low-RAM (<5 GB) FP32/BF16 reference runner & outlier inspector for google/gemma-4-E2B-it."""

import json
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

SNAP = r"G:\moto_temp\hf_cache\hub\models--google--gemma-4-E2B-it\snapshots\4adf15748de9e1a0097b6274cee9c15836c41c37"
ST_PATH = os.path.join(SNAP, "model.safetensors")
CFG_PATH = os.path.join(SNAP, "config.json")


def rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float = 1e-6) -> torch.Tensor:
    var = (x * x).mean(dim=-1, keepdim=True)
    y = x * torch.rsqrt(var + eps)
    return y * w if w is not None else y


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat([-x[..., d:], x[..., :d]], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [heads, seq, hd], cos/sin: [seq, hd]
    return x * cos.unsqueeze(0) + rotate_half(x) * sin.unsqueeze(0)


def build_rope_tables(max_pos: int = 1024):
    # sliding: hd=256, theta=10000
    pos = torch.arange(max_pos, dtype=torch.float32)
    inv_s = 1.0 / (10000.0 ** (torch.arange(0, 256, 2, dtype=torch.float32) / 256.0))
    fr_s = pos[:, None] * inv_s[None, :]
    emb_s = torch.cat([fr_s, fr_s], dim=-1)
    cos_s, sin_s = emb_s.cos(), emb_s.sin()

    # full: hd=512, partial_rotary_factor=0.25 -> 64 angles, theta=1e6
    inv_rot = 1.0 / (1000000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 512.0))
    inv_g = torch.cat([inv_rot, torch.zeros(256 - 64, dtype=torch.float32)], dim=0)
    fr_g = pos[:, None] * inv_g[None, :]
    emb_g = torch.cat([fr_g, fr_g], dim=-1)
    cos_g, sin_g = emb_g.cos(), emb_g.sin()
    return cos_s, sin_s, cos_g, sin_g


def make_spin_q(dim: int = 1536, seed: int = 42) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((dim, dim), dtype=np.float64)
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    return torch.from_numpy((q * d[None, :]).astype(np.float32))


def main():
    t0 = time.time()
    with open(CFG_PATH, "r") as f:
        cfg = json.load(f)["text_config"]
    layer_types = cfg["layer_types"]
    num_layers = cfg["num_hidden_layers"]
    first_kv_shared = num_layers - cfg["num_kv_shared_layers"]  # 15
    H = cfg["hidden_size"]  # 1536
    PLE_D = cfg["hidden_size_per_layer_input"]  # 256

    tok = AutoTokenizer.from_pretrained(SNAP)
    cos_s_all, sin_s_all, cos_g_all, sin_g_all = build_rope_tables(1024)
    q_mat = make_spin_q(H, 42)

    sf = safe_open(ST_PATH, framework="pt", device="cpu")
    emb_slice = sf.get_slice("model.language_model.embed_tokens.weight")
    ple_slice = sf.get_slice("model.language_model.embed_tokens_per_layer.weight")

    # Load all non-huge weights in BF16 (~3.8 GB total RAM)
    print("Loading 35 decoder layers (BF16)...")
    layers = []
    for i in range(num_layers):
        p = f"model.language_model.layers.{i}."
        d = {
            "in_norm": sf.get_tensor(p + "input_layernorm.weight").float(),
            "post_attn_norm": sf.get_tensor(p + "post_attention_layernorm.weight").float(),
            "pre_ff_norm": sf.get_tensor(p + "pre_feedforward_layernorm.weight").float(),
            "post_ff_norm": sf.get_tensor(p + "post_feedforward_layernorm.weight").float(),
            "layer_scalar": float(sf.get_tensor(p + "layer_scalar").float().item()),
            "q_proj": sf.get_tensor(p + "self_attn.q_proj.weight"),
            "o_proj": sf.get_tensor(p + "self_attn.o_proj.weight"),
            "q_norm": sf.get_tensor(p + "self_attn.q_norm.weight").float(),
            "gate_proj": sf.get_tensor(p + "mlp.gate_proj.weight"),
            "up_proj": sf.get_tensor(p + "mlp.up_proj.weight"),
            "down_proj": sf.get_tensor(p + "mlp.down_proj.weight"),
            "ple_gate": sf.get_tensor(p + "per_layer_input_gate.weight"),
            "ple_proj": sf.get_tensor(p + "per_layer_projection.weight"),
            "post_ple_norm": sf.get_tensor(p + "post_per_layer_input_norm.weight").float(),
        }
        if i < first_kv_shared:
            d["k_proj"] = sf.get_tensor(p + "self_attn.k_proj.weight")
            d["v_proj"] = sf.get_tensor(p + "self_attn.v_proj.weight")
            d["k_norm"] = sf.get_tensor(p + "self_attn.k_norm.weight").float()
        layers.append(d)

    final_norm_w = sf.get_tensor("model.language_model.norm.weight").float()
    ple_model_proj = sf.get_tensor("model.language_model.per_layer_model_projection.weight")
    ple_model_norm = sf.get_tensor("model.language_model.per_layer_projection_norm.weight").float()
    print(f"Loaded in {time.time() - t0:.1f}s")
    print("layer_scalars:", [round(x["layer_scalar"], 4) for x in layers])

    def run_prompt(user_text: str, max_new: int = 32, trace_outliers: bool = False):
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tok.encode(prompt, add_special_tokens=False)
        print(f"\n=== PROMPT ({len(ids)} toks): {repr(user_text)} ===")
        print("Template:", repr(prompt))

        past_kv = {}  # layer_idx -> (K [1, seq, hd], V [1, seq, hd])
        gen = []
        cur_ids = ids

        for step in range(max_new):
            t_arr = np.array(cur_ids, dtype=np.int64)
            S = len(cur_ids)
            pos_start = 0 if step == 0 else (len(ids) + step - 1)
            pos_ids = torch.arange(pos_start, pos_start + S)

            # Row-wise embedding lookup from safetensors
            emb = torch.stack([emb_slice[int(tid)].float() for tid in t_arr], dim=0) * math.sqrt(H)  # [S, 1536]
            ple_tok = torch.stack([ple_slice[int(tid)].float() for tid in t_arr], dim=0) * math.sqrt(PLE_D)
            ple_tok = ple_tok.view(S, num_layers, PLE_D)

            ple_ctx = (emb @ ple_model_proj.float().t()) * (H ** -0.5)
            ple_ctx = rms_norm(ple_ctx.view(S, num_layers, PLE_D), ple_model_norm, 1e-6)
            ple_all = (ple_ctx + ple_tok) * (2.0 ** -0.5)  # [S, 35, 256]

            h = emb
            shared_kv = {}
            max_raw, max_rot = [], []

            for i in range(num_layers):
                ld = layers[i]
                is_slide = (layer_types[i] == "sliding_attention")
                hd = 256 if is_slide else 512
                cos = (cos_s_all if is_slide else cos_g_all)[pos_ids]
                sin = (sin_s_all if is_slide else sin_g_all)[pos_ids]

                if trace_outliers and step == 0:
                    max_raw.append(float(h.abs().max()))
                    max_rot.append(float((h @ q_mat).abs().max()))

                res = h
                hn = rms_norm(h, ld["in_norm"], 1e-6)
                q = (hn @ ld["q_proj"].float().t()).view(S, 8, hd)
                q = apply_rope(rms_norm(q, ld["q_norm"], 1e-6).transpose(0, 1), cos, sin)  # [8, S, hd]

                if i < first_kv_shared:
                    k = (hn @ ld["k_proj"].float().t()).view(S, 1, hd)
                    k = apply_rope(rms_norm(k, ld["k_norm"], 1e-6).transpose(0, 1), cos, sin)  # [1, S, hd]
                    v = (hn @ ld["v_proj"].float().t()).view(S, 1, hd)
                    v = rms_norm(v, None, 1e-6).transpose(0, 1)  # [1, S, hd]
                    if i in past_kv:
                        pk, pv = past_kv[i]
                        k = torch.cat([pk, k], dim=1)
                        v = torch.cat([pv, v], dim=1)
                    past_kv[i] = (k, v)
                    if i in (13, 14):
                        shared_kv[layer_types[i]] = (k, v)
                else:
                    k, v = shared_kv[layer_types[i]]

                tot_len = k.shape[1]
                # Attention mask (scaling=1.0!)
                q_pos = pos_ids[:, None]
                k_pos = torch.arange(tot_len)[None, :]
                allow = (k_pos <= q_pos)
                if is_slide:
                    allow = allow & ((q_pos - k_pos) < 512)
                mask = torch.where(allow, 0.0, -1e9)

                scores = torch.matmul(q, k.transpose(1, 2)) + mask.unsqueeze(0)  # [8, S, tot_len]
                probs = F.softmax(scores, dim=-1)
                ao = torch.matmul(probs, v).transpose(0, 1).contiguous().view(S, 8 * hd)
                o = ao @ ld["o_proj"].float().t()
                h = res + rms_norm(o, ld["post_attn_norm"], 1e-6)

                res = h
                fn = rms_norm(h, ld["pre_ff_norm"], 1e-6)
                ff = (gelu_tanh(fn @ ld["gate_proj"].float().t()) * (fn @ ld["up_proj"].float().t())) @ ld["down_proj"].float().t()
                h = res + rms_norm(ff, ld["post_ff_norm"], 1e-6)

                res = h
                pg = gelu_tanh(h @ ld["ple_gate"].float().t()) * ple_all[:, i, :]
                pp = pg @ ld["ple_proj"].float().t()
                h = res + rms_norm(pp, ld["post_ple_norm"], 1e-6)
                h = h * ld["layer_scalar"]

            if trace_outliers and step == 0:
                print(f"Max|h| RAW (layers 0..34): peak={max(max_raw):.1f}, min={min(max_raw):.1f}, per-5={[round(x,1) for x in max_raw[::5]]}")
                print(f"Max|h| ROT (layers 0..34): peak={max(max_rot):.1f}, min={min(max_rot):.1f}, per-5={[round(x,1) for x in max_rot[::5]]}")

            h_final = rms_norm(h[-1], final_norm_w, 1e-6)  # [1536]
            # Tied lm_head logits via chunked matmul against embed_tokens BF16
            emb_full = emb_slice[:]  # [262144, 1536] bf16
            logits = (h_final.unsqueeze(0) @ emb_full.float().t()).squeeze(0)
            nxt = int(torch.argmax(logits).item())
            del emb_full
            if nxt in (1, 106, 50):
                break
            gen.append(nxt)
            cur_ids = [nxt]

        print("OUT:", tok.decode(gen, skip_special_tokens=False))
        return ids, gen

    with torch.no_grad():
        run_prompt("What is 2+2?", max_new=16, trace_outliers=True)
        run_prompt("Fix grammar and spelling: me and sarah went to the doctor yesterday she sayd i gotta take xrays", max_new=36, trace_outliers=False)


if __name__ == "__main__":
    main()
