#!/usr/bin/env python3
"""Fast 35-layer Gemma 4 E2B end-to-end quantization check (FP16-stored weights, AVX2 FP32 compute)."""

import gc, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

sys.path.insert(0, r"G:\moto_temp\qnn_llm\src")
import ref_gemma4 as rg


def q_pc_f16(w: torch.Tensor, bits: int = 4) -> torch.Tensor:
    wf = w.float()
    qmax = (1 << (bits - 1)) - 1
    sc = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
    return (torch.clamp(torch.round(wf / sc), -qmax, qmax) * sc).half()


def q_lpbq_f16(w: torch.Tensor, bsz: int = 32) -> torch.Tensor:
    wf = w.float()
    oc, ic = wf.shape
    wb = wf.view(oc, ic // bsz, bsz)
    b_req = (wb.abs().amax(dim=2) / 7.0).clamp(min=1e-8)
    ch_sc = b_req.amax(dim=1) / 15.0
    isc = torch.clamp(torch.ceil(b_req / ch_sc[:, None]), 1, 15)
    eff = (ch_sc[:, None] * isc)[:, :, None]
    return (torch.clamp(torch.round(wb / eff), -7, 7) * eff).view(oc, ic).half()


def run_mode(mode: str, sf, emb_slice, ple_slice, pm_proj, pm_norm, final_norm_w, lt, cos_s, sin_s, cos_g, sin_g, tok):
    t0 = time.time()
    qfn = (lambda w: w.half()) if mode == "fp16" else ((lambda w: q_pc_f16(w, 4)) if mode == "w4_pc" else (lambda w: q_lpbq_f16(w, 32)))
    layers = []
    for i in range(35):
        p = f"model.language_model.layers.{i}."
        d = {
            "in_norm": sf.get_tensor(p + "input_layernorm.weight").float(),
            "post_attn_norm": sf.get_tensor(p + "post_attention_layernorm.weight").float(),
            "pre_ff_norm": sf.get_tensor(p + "pre_feedforward_layernorm.weight").float(),
            "post_ff_norm": sf.get_tensor(p + "post_feedforward_layernorm.weight").float(),
            "layer_scalar": float(sf.get_tensor(p + "layer_scalar").float().item()),
            "q_proj": qfn(sf.get_tensor(p + "self_attn.q_proj.weight")),
            "o_proj": qfn(sf.get_tensor(p + "self_attn.o_proj.weight")),
            "q_norm": sf.get_tensor(p + "self_attn.q_norm.weight").float(),
            "gate_proj": qfn(sf.get_tensor(p + "mlp.gate_proj.weight")),
            "up_proj": qfn(sf.get_tensor(p + "mlp.up_proj.weight")),
            "down_proj": qfn(sf.get_tensor(p + "mlp.down_proj.weight")),
            "ple_gate": (sf.get_tensor(p + "per_layer_input_gate.weight").half() if mode == "fp16" else q_pc_f16(sf.get_tensor(p + "per_layer_input_gate.weight"), 8)),
            "ple_proj": (sf.get_tensor(p + "per_layer_projection.weight").half() if mode == "fp16" else q_pc_f16(sf.get_tensor(p + "per_layer_projection.weight"), 8)),
            "post_ple_norm": sf.get_tensor(p + "post_per_layer_input_norm.weight").float(),
        }
        if i < 15:
            d["k_proj"] = qfn(sf.get_tensor(p + "self_attn.k_proj.weight"))
            d["v_proj"] = qfn(sf.get_tensor(p + "self_attn.v_proj.weight"))
            d["k_norm"] = sf.get_tensor(p + "self_attn.k_norm.weight").float()
        layers.append(d)
    # Quantize tied emb_lm in 4 chunks so peak host RAM stays <5 GB!
    emb_lm = torch.empty((262144, 1536), dtype=torch.float16)
    for c0 in range(0, 262144, 65536):
        c1 = c0 + 65536
        sl = emb_slice[c0:c1]
        emb_lm[c0:c1] = sl.half() if mode == "fp16" else q_pc_f16(sl, 8)
        del sl

    def gen(text: str, max_new: int = 8):
        pr = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(pr, add_special_tokens=False)
        past_kv, out_toks, cur = {}, [], ids
        first_hf = None
        for step in range(max_new):
            S = len(cur)
            p0 = 0 if step == 0 else (len(ids) + step - 1)
            pids = torch.arange(p0, p0 + S)
            emb = torch.stack([emb_slice[int(t)].float() for t in cur], 0) * math.sqrt(1536)
            ple_tok = (torch.stack([ple_slice[int(t)].float() for t in cur], 0) * math.sqrt(256)).view(S, 35, 256)
            ple_ctx = rg.rms_norm(((emb @ pm_proj.t()) * (1536 ** -0.5)).view(S, 35, 256), pm_norm)
            ple_all = (ple_ctx + ple_tok) * (2.0 ** -0.5)
            h = emb
            skv = {}
            for i in range(35):
                ld = layers[i]
                is_sl = lt[i] == "sliding_attention"
                hd = 256 if is_sl else 512
                c, s = (cos_s if is_sl else cos_g)[pids], (sin_s if is_sl else sin_g)[pids]
                res = h
                hn = rg.rms_norm(h, ld["in_norm"])
                q = rg.apply_rope(rg.rms_norm(F.linear(hn, ld["q_proj"].float()).view(S, 8, hd), ld["q_norm"]).transpose(0, 1), c, s)
                if i < 15:
                    k = rg.apply_rope(rg.rms_norm(F.linear(hn, ld["k_proj"].float()).view(S, 1, hd), ld["k_norm"]).transpose(0, 1), c, s)
                    v = rg.rms_norm(F.linear(hn, ld["v_proj"].float()).view(S, 1, hd), None).transpose(0, 1)
                    if i in past_kv:
                        pk, pv = past_kv[i]
                        k, v = torch.cat([pk, k], 1), torch.cat([pv, v], 1)
                    past_kv[i] = (k, v)
                    if i in (13, 14):
                        skv[lt[i]] = (k, v)
                else:
                    k, v = skv[lt[i]]
                kp = torch.arange(k.shape[1])[None, :]
                qp = pids[:, None]
                al = (kp <= qp) & ((qp - kp < 512) if is_sl else True)
                mk = torch.where(al, 0.0, -1e9)
                prb = F.softmax(torch.matmul(q, k.transpose(1, 2)) + mk.unsqueeze(0), dim=-1)
                ao = torch.matmul(prb, v).transpose(0, 1).contiguous().view(S, 8 * hd)
                h = res + rg.rms_norm(F.linear(ao, ld["o_proj"].float()), ld["post_attn_norm"])
                res = h
                fn = rg.rms_norm(h, ld["pre_ff_norm"])
                mid = rg.gelu_tanh(F.linear(fn, ld["gate_proj"].float())) * F.linear(fn, ld["up_proj"].float())
                h = res + rg.rms_norm(F.linear(mid, ld["down_proj"].float()), ld["post_ff_norm"])
                res = h
                pg = rg.gelu_tanh(F.linear(h, ld["ple_gate"].float())) * ple_all[:, i, :]
                h = (res + rg.rms_norm(F.linear(pg, ld["ple_proj"].float()), ld["post_ple_norm"])) * ld["layer_scalar"]
            hf = rg.rms_norm(h[-1], final_norm_w)
            if step == 0:
                first_hf = hf.detach().clone()
            # Chunked float32 lm_head to keep temp RAM <200MB
            best_v, nxt = -1e9, 0
            for c0 in range(0, 262144, 65536):
                c1 = c0 + 65536
                lg = F.linear(hf.unsqueeze(0), emb_lm[c0:c1].float()).squeeze(0)
                mv, mi = lg.max(0)
                if float(mv) > best_v:
                    best_v = float(mv); nxt = c0 + int(mi)
            if nxt in (1, 106, 50):
                break
            out_toks.append(nxt)
            cur = [nxt]
        return first_hf, tok.decode(out_toks)

    with torch.no_grad():
        hf1, o1 = gen("What is 2+2?", 8)
        hf2, o2 = gen("Fix grammar: me and sarah went to the doctor yesterday she sayd i gotta take xrays", 18)
    print(f"[{mode}] ({time.time()-t0:.1f}s)\n  2+2: {repr(o1)}\n  grammar: {repr(o2)}", flush=True)
    del layers, emb_lm
    gc.collect()
    return hf1, hf2


def main():
    with open(rg.CFG_PATH) as f:
        lt = json.load(f)["text_config"]["layer_types"]
    tok = AutoTokenizer.from_pretrained(rg.SNAP)
    cos_s, sin_s, cos_g, sin_g = rg.build_rope_tables(512)
    sf = safe_open(rg.ST_PATH, framework="pt", device="cpu")
    emb_s = sf.get_slice("model.language_model.embed_tokens.weight")
    ple_s = sf.get_slice("model.language_model.embed_tokens_per_layer.weight")
    pm_proj = sf.get_tensor("model.language_model.per_layer_model_projection.weight").float()
    pm_norm = sf.get_tensor("model.language_model.per_layer_projection_norm.weight").float()
    fn_w = sf.get_tensor("model.language_model.norm.weight").float()

    r1, r2 = run_mode("fp16", sf, emb_s, ple_s, pm_proj, pm_norm, fn_w, lt, cos_s, sin_s, cos_g, sin_g, tok)
    for m in ("w4_pc", "w4_lpbq"):
        h1, h2 = run_mode(m, sf, emb_s, ple_s, pm_proj, pm_norm, fn_w, lt, cos_s, sin_s, cos_g, sin_g, tok)
        c1 = float(torch.dot(r1, h1) / (r1.norm() * h1.norm()))
        c2 = float(torch.dot(r2, h2) / (r2.norm() * h2.norm()))
        print(f"  -> {m} final_hidden cos vs fp16: p1={c1:.5f}, p2={c2:.5f}", flush=True)


if __name__ == "__main__":
    main()
