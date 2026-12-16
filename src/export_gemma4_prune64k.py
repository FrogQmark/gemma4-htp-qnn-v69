#!/usr/bin/env python3
"""Export regional pruned Shard 4 & MTP variants:
  - pt_en  (65,536 = 4 x 16,384): Portuguese + English
  - in_en  (98,304 = 6 x 16,384): English + 8 Indian scripts (34,209 Indic tokens + ~64K English/ASCII)
"""
import argparse, json, math, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

sys.path.insert(0, r"G:\moto_temp\qnn_llm\src")
import ref_gemma4 as rg
from export_gemma4_mtp import conv1x1, TiledConvOut, ScaledRMSNorm, MtpBlockOnnx, MAX_PAST, H_EXT, H_MTP

SNAP = r"G:\moto_temp\g4_qat_snap"
MTP_PT = r"E:\moto_temp\qnn_tmp\mtp_test\e2b_mtp_drafter.pt"
FINAL_DIR = r"G:\moto_temp\qnn_llm\gemma4_e2b\ctx_v69_640"

INDIC_RANGES = [
    (0x0900, 0x097F), (0x0980, 0x09FF), (0x0A00, 0x0A7F), (0x0A80, 0x0AFF),
    (0x0B80, 0x0BFF), (0x0C00, 0x0C7F), (0x0C80, 0x0CFF), (0x0D00, 0x0D7F),
]


def is_indic(s: str) -> bool:
    return any(lo <= ord(c) <= hi for c in s for lo, hi in INDIC_RANGES)


def is_latin_or_ascii(s: str, allow_latin_ext: bool) -> bool:
    for ch in s:
        o = ord(ch)
        if o < 128 or ch == "\u2581" or (0x2000 <= o <= 0x206F):
            continue
        if allow_latin_ext and (0x0080 <= o <= 0x024F):
            continue
        return False
    return True


def build_vocab(variant: str) -> tuple[np.ndarray, int]:
    tok_j = json.load(open(os.path.join(SNAP, "tokenizer.json"), encoding="utf-8"))
    vocab = list(tok_j["model"]["vocab"].keys())
    added = {a["id"] for a in tok_j.get("added_tokens", [])}

    if variant == "pt_en":
        v_kept = 65536
        def is_ok(tid, s):
            if tid < 512 or tid in added: return True
            if s.startswith("<unused"): return False
            return is_latin_or_ascii(s, allow_latin_ext=True)
        must_keep = [
            tid for tid, s in enumerate(vocab)
            if is_ok(tid, s) and (tid < 512 or tid in added or len(s) <= 2 or (any("0" <= c <= "9" for c in s) and len(s) <= 4))
        ]
        must_set = set(must_keep)
        rest = [tid for tid, s in enumerate(vocab) if tid not in must_set and is_ok(tid, s)]
        kept = sorted(must_keep + rest[: max(0, v_kept - len(must_keep))])[:v_kept]
        map_name = "vocab_map_64k.bin"
    else:  # in_en
        v_kept = 98304  # 6 x 16384
        must_keep = []
        for tid, s in enumerate(vocab):
            if s.startswith("<unused") and tid not in added:
                continue
            if tid < 512 or tid in added or is_indic(s):
                must_keep.append(tid)
            elif is_latin_or_ascii(s, allow_latin_ext=False) and (len(s) <= 2 or (any("0" <= c <= "9" for c in s) and len(s) <= 4)):
                must_keep.append(tid)
        must_set = set(must_keep)
        rest = [
            tid for tid, s in enumerate(vocab)
            if tid not in must_set and not s.startswith("<unused") and is_latin_or_ascii(s, allow_latin_ext=False)
        ]
        kept = sorted(must_keep + rest[: max(0, v_kept - len(must_keep))])[:v_kept]
        map_name = "vocab_map_in96k.bin"

    assert len(kept) == v_kept
    arr = np.array(kept, dtype=np.int32)
    os.makedirs(FINAL_DIR, exist_ok=True)
    arr.tofile(os.path.join(FINAL_DIR, map_name))
    print(f"Wrote {map_name} ({v_kept} tokens, max_tid={arr[-1]})", flush=True)
    return arr, v_kept


class Shard4Pruned(nn.Module):
    def __init__(self, norm_w: torch.Tensor, lm_w: torch.Tensor, n_chunks: int):
        super().__init__()
        self.n_chunks = n_chunks
        self.norm = ScaledRMSNorm(norm_w, 1e-6)
        self.lm_head = TiledConvOut(lm_w, tile=768)

    def forward(self, hidden):
        x = self.norm(hidden).t().view(1, H_EXT, 1, 1)
        chunks = self.lm_head(x).view(self.n_chunks, 16384)
        return torch.amax(chunks, dim=-1, keepdim=False), torch.argmax(chunks, dim=-1, keepdim=False).to(torch.int32)


class MtpPruned(nn.Module):
    def __init__(self, sd: dict, lm_w: torch.Tensor, n_chunks: int):
        super().__init__()
        self.n_chunks = n_chunks
        self.pre_proj = conv1x1(sd["pre_proj.weight"])
        self.blocks = nn.ModuleList([
            MtpBlockOnnx(sd, l, sd["local_query_norm.weight"], sd["global_query_norm.weight"])
            for l in range(4)
        ])
        self.final_norm = ScaledRMSNorm(sd["final_norm.weight"])
        self.lm_head = TiledConvOut(lm_w, tile=1024)
        self.post_proj = conv1x1(sd["post_proj.weight"])

    def forward(self, emb_in, h_in, mask, cos_s, sin_s, cos_f, sin_f, k13, v13, k14, v14):
        act = torch.cat([emb_in, h_in], dim=-1).t().view(1, 2 * H_EXT, 1, 1)
        x = self.pre_proj(act).view(H_MTP, 1).t()
        m2d = torch.cat([mask.squeeze(0)] * 4, dim=0)
        c2s, s2s = torch.cat([cos_s] * 4, dim=0), torch.cat([sin_s] * 4, dim=0)
        c2f, s2f = torch.cat([cos_f] * 4, dim=0), torch.cat([sin_f] * 4, dim=0)
        k13_2, v13_2, k14_2, v14_2 = k13.squeeze(0), v13.squeeze(0), k14.squeeze(0), v14.squeeze(0)
        for blk in self.blocks:
            x = blk(x, m2d, c2s, s2s, k13_2, v13_2) if blk.is_sliding else blk(x, m2d, c2f, s2f, k14_2, v14_2)
        xf = self.final_norm(x).t().view(1, H_MTP, 1, 1)
        chunks = self.lm_head(xf).view(self.n_chunks, 16384)
        chunk_vals, chunk_idx_i64 = torch.topk(chunks, k=2, dim=-1)
        return chunk_vals, chunk_idx_i64.to(torch.int32), self.post_proj(xf).view(H_EXT, 1).t()


def build_ov(onnx_path: str, is_shard4: bool, bsz: int) -> dict:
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
        t.ClearField("raw_data"); t.ClearField("float_data"); t.ClearField("external_data")
        return arr

    act_v2 = []
    if not is_shard4:
        act_v2.append({"name": "mask", "bw": 16, "dtype": "int", "is_sym": False, "enc_type": "PER_TENSOR", "scale": [1000.0 / 65535.0], "offset": [-65535.0]})
        for nm in ("cos_s", "sin_s", "cos_f", "sin_f"):
            act_v2.append({"name": nm, "bw": 16, "dtype": "int", "is_sym": False, "enc_type": "PER_TENSOR", "scale": [2.0 / 65535.0], "offset": [-32768.0]})

    p_encs = []
    for n in om.graph.node:
        if n.op_type == "Conv" and "lm_head" in n.name:
            wn = n.input[1]
            arr = read_arr(inits[wn])
            oc, ic = arr.shape[0], arr.shape[1]
            wb = arr.reshape(oc, ic).reshape(oc, ic // bsz, bsz)
            b_req = np.maximum(np.abs(wb).max(axis=2) / 7.0, 1e-8)
            ch_sc = np.maximum(b_req.max(axis=1) / 15.0, 1e-10)
            isc = np.clip(np.ceil(b_req / ch_sc[:, None]), 1, 15).astype(int)
            p_encs.append({
                "name": wn, "bw": 8, "compressed_bw": 4, "is_sym": True, "dtype": "int",
                "enc_type": "LPBQ", "block_size": bsz,
                "scale": ch_sc.astype(float).tolist(), "offset": [-8] * oc,
                "per_block_int_scale": isc.reshape(-1).tolist(),
            })

    for init in om.graph.initializer:
        if len(init.dims) == 1 and init.data_type == onnx.TensorProto.FLOAT and init.dims[0] >= 64:
            arr = read_arr(init)
            m = max(float(np.abs(arr).max()), 1e-6)
            p_encs.append({
                "name": init.name, "bw": 16, "is_sym": True, "dtype": "int",
                "enc_type": "PER_TENSOR", "scale": [m / 32767.0], "offset": [-32768],
            })
    return {"version": "1.0.0", "activation_encodings": act_v2, "param_encodings": p_encs}


def gen_calib(mtp_mod: MtpPruned, kept: np.ndarray, out_dir: str, variant: str):
    cal_dir = os.path.join(out_dir, "cal")
    os.makedirs(cal_dir, exist_ok=True)
    lt = json.load(open(f"{SNAP}\\config.json"))["text_config"]["layer_types"]
    tok = AutoTokenizer.from_pretrained(SNAP)
    cos_s_t, sin_s_t, cos_g_t, sin_g_t = rg.build_rope_tables(MAX_PAST)
    sf = safe_open(f"{SNAP}\\model.safetensors", framework="pt", device="cpu")
    emb_s = sf.get_slice("model.language_model.embed_tokens.weight")
    ple_s = sf.get_slice("model.language_model.embed_tokens_per_layer.weight")
    pm_proj = sf.get_tensor("model.language_model.per_layer_model_projection.weight").float()
    pm_norm = sf.get_tensor("model.language_model.per_layer_projection_norm.weight").float()
    fn_w = sf.get_tensor("model.language_model.norm.weight").float()

    layers = []
    for i in range(35):
        p = f"model.language_model.layers.{i}."
        d = {
            "in_norm": sf.get_tensor(p + "input_layernorm.weight").float(),
            "post_attn_norm": sf.get_tensor(p + "post_attention_layernorm.weight").float(),
            "pre_ff_norm": sf.get_tensor(p + "pre_feedforward_layernorm.weight").float(),
            "post_ff_norm": sf.get_tensor(p + "post_feedforward_layernorm.weight").float(),
            "layer_scalar": float(sf.get_tensor(p + "layer_scalar").float().item()),
            "q_proj": sf.get_tensor(p + "self_attn.q_proj.weight").half(),
            "o_proj": sf.get_tensor(p + "self_attn.o_proj.weight").half(),
            "q_norm": sf.get_tensor(p + "self_attn.q_norm.weight").float(),
            "gate_proj": sf.get_tensor(p + "mlp.gate_proj.weight").half(),
            "up_proj": sf.get_tensor(p + "mlp.up_proj.weight").half(),
            "down_proj": sf.get_tensor(p + "mlp.down_proj.weight").half(),
            "ple_gate": sf.get_tensor(p + "per_layer_input_gate.weight").half(),
            "ple_proj": sf.get_tensor(p + "per_layer_projection.weight").half(),
            "post_ple_norm": sf.get_tensor(p + "post_per_layer_input_norm.weight").float(),
        }
        if i < 15:
            d["k_proj"] = sf.get_tensor(p + "self_attn.k_proj.weight").half()
            d["v_proj"] = sf.get_tensor(p + "self_attn.v_proj.weight").half()
            d["k_norm"] = sf.get_tensor(p + "self_attn.k_norm.weight").float()
        layers.append(d)

    calib_prompts = [
        "Fix the grammar and spelling only: Me and him goes to store yesterday for buy some milk.",
        "Classify this message as scam or legit and return ONLY JSON with keys label and confidence: 'URGENT: Your bank account was suspended, click bit.ly/verify to unlock.'",
        "Explain briefly in 2 sentences why the sky is blue.",
    ]
    if variant == "in_en":
        calib_prompts.append("आसमान नीला क्यों होता है? संक्षेप में समझाएं।")

    mtp_lines, s4_lines = [], []
    k13_pad = torch.zeros((1, MAX_PAST, 256), dtype=torch.float32)
    v13_pad = torch.zeros((1, MAX_PAST, 256), dtype=torch.float32)
    k14_pad = torch.zeros((1, MAX_PAST, 512), dtype=torch.float32)
    v14_pad = torch.zeros((1, MAX_PAST, 512), dtype=torch.float32)
    sample_idx = 0
    for cp in calib_prompts:
        pr = tok.apply_chat_template([{"role": "user", "content": cp}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(pr, add_special_tokens=False)
        S = len(ids)
        pids = torch.arange(S)
        with torch.no_grad():
            emb = torch.stack([emb_s[int(t)].float() for t in ids], 0) * math.sqrt(1536)
            ple_tok = (torch.stack([ple_s[int(t)].float() for t in ids], 0) * math.sqrt(256)).view(S, 35, 256)
            ple_ctx = rg.rms_norm(((emb @ pm_proj.t()) * (1536 ** -0.5)).view(S, 35, 256), pm_norm)
            ple_all = (ple_ctx + ple_tok) * (2.0 ** -0.5)
            h = emb
            kv13 = kv14 = None
            for i in range(35):
                ld = layers[i]
                is_sl = lt[i] == "sliding_attention"
                hd = 256 if is_sl else 512
                c, s = (cos_s_t if is_sl else cos_g_t)[pids], (sin_s_t if is_sl else sin_g_t)[pids]
                res = h
                hn = rg.rms_norm(h, ld["in_norm"])
                q = rg.apply_rope(rg.rms_norm(F.linear(hn, ld["q_proj"].float()).view(S, 8, hd), ld["q_norm"]).transpose(0, 1), c, s)
                if i < 15:
                    k = rg.apply_rope(rg.rms_norm(F.linear(hn, ld["k_proj"].float()).view(S, 1, hd), ld["k_norm"]).transpose(0, 1), c, s)
                    v = rg.rms_norm(F.linear(hn, ld["v_proj"].float()).view(S, 1, hd), None).transpose(0, 1)
                    if i == 13: kv13 = (k, v)
                    if i == 14: kv14 = (k, v)
                else:
                    k, v = kv13 if is_sl else kv14
                mk = torch.where(torch.arange(S)[None, :] <= pids[:, None], 0.0, -1e9)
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

            hf_all = rg.rms_norm(h, fn_w)
            k13_pad.zero_(); v13_pad.zero_(); k14_pad.zero_(); v14_pad.zero_()
            k13_pad[:, :S, :] = kv13[0]; v13_pad[:, :S, :] = kv13[1]
            k14_pad[:, :S, :] = kv14[0]; v14_pad[:, :S, :] = kv14[1]

            for pos_idx in [S - 3, S - 2, S - 1]:
                s4_p = os.path.join(cal_dir, f"s4_{sample_idx}.raw")
                h[pos_idx : pos_idx + 1].numpy().astype(np.float32).tofile(s4_p)
                s4_lines.append(f"hidden_in:={s4_p}")

                emb_cur = emb_s[ids[pos_idx]].float().unsqueeze(0) * math.sqrt(1536)
                h_cur = hf_all[pos_idx - 1 : pos_idx]
                mask = torch.full((1, 1, MAX_PAST), -1000.0, dtype=torch.float32)
                mask[:, :, :pos_idx] = 0.0
                cs, ss = cos_s_t[pos_idx : pos_idx + 1, :128], sin_s_t[pos_idx : pos_idx + 1, :128]
                cf, sf_ = cos_g_t[pos_idx : pos_idx + 1, :64], sin_g_t[pos_idx : pos_idx + 1, :64]

                sdir = os.path.join(cal_dir, f"c{sample_idx*2}")
                os.makedirs(sdir, exist_ok=True)
                tensors = {"emb_in": emb_cur, "h_in": h_cur, "mask": mask, "cos_s": cs, "sin_s": ss, "cos_f": cf, "sin_f": sf_,
                           "k13": k13_pad, "v13": v13_pad, "k14": k14_pad, "v14": v14_pad}
                mtp_lines.append(" ".join(f"{k}:={os.path.join(sdir, k + '.raw')}" for k in tensors))
                for k, v in tensors.items():
                    v.numpy().astype(np.float32).tofile(os.path.join(sdir, f"{k}.raw"))

                cv, cidx, post = mtp_mod(emb_cur, h_cur, mask, cs, ss, cf, sf_, k13_pad, v13_pad, k14_pad, v14_pad)
                bc = int(cv[:, 0].argmax().item())
                next_tok = int(kept[bc * 16384 + int(cidx[bc, 0].item())])
                emb_nxt = emb_s[next_tok].float().unsqueeze(0) * math.sqrt(1536)
                cs1, ss1 = cos_s_t[pos_idx + 1 : pos_idx + 2, :128], sin_s_t[pos_idx + 1 : pos_idx + 2, :128]
                cf1, sf1 = cos_g_t[pos_idx + 1 : pos_idx + 2, :64], sin_g_t[pos_idx + 1 : pos_idx + 2, :64]
                sdir1 = os.path.join(cal_dir, f"c{sample_idx*2+1}")
                os.makedirs(sdir1, exist_ok=True)
                tensors1 = {"emb_in": emb_nxt, "h_in": post, "mask": mask, "cos_s": cs1, "sin_s": ss1, "cos_f": cf1, "sin_f": sf1,
                            "k13": k13_pad, "v13": v13_pad, "k14": k14_pad, "v14": v14_pad}
                mtp_lines.append(" ".join(f"{k}:={os.path.join(sdir1, k + '.raw')}" for k in tensors1))
                for k, v in tensors1.items():
                    v.numpy().astype(np.float32).tofile(os.path.join(sdir1, f"{k}.raw"))
                sample_idx += 1

    open(os.path.join(out_dir, "cal_mtp.txt"), "w").write("\n".join(mtp_lines) + "\n")
    open(os.path.join(out_dir, "cal_s4.txt"), "w").write("\n".join(s4_lines) + "\n")
    print(f"Generated {len(mtp_lines)} MTP + {len(s4_lines)} S4 calibration samples.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="in_en", choices=["pt_en", "in_en"])
    args = ap.parse_args()
    tag = "64k" if args.variant == "pt_en" else "in96k"
    out_dir = rf"E:\moto_temp\qnn_tmp\g4_prune_{tag}"
    os.makedirs(out_dir, exist_ok=True)

    kept, v_kept = build_vocab(args.variant)
    n_chunks = v_kept // 16384
    kept_t = torch.from_numpy(kept).long()

    sf = safe_open(os.path.join(SNAP, "model.safetensors"), framework="pt", device="cpu")
    norm_w = sf.get_tensor("model.language_model.norm.weight").float()
    emb_w = sf.get_tensor("model.language_model.embed_tokens.weight").float()[kept_t]
    del sf
    s4_mod = Shard4Pruned(norm_w, emb_w, n_chunks).eval()
    s4_onnx = os.path.join(out_dir, f"shard4_{tag}.onnx")
    with torch.no_grad():
        torch.onnx.export(s4_mod, (torch.zeros(1, H_EXT),), s4_onnx, input_names=["hidden_in"],
                          output_names=["chunk_vals", "chunk_idx"], opset_version=14, do_constant_folding=True, dynamo=False)
    del s4_mod, emb_w
    json.dump(build_ov(s4_onnx, True, 128), open(os.path.join(out_dir, f"shard4_{tag}_ov.json"), "w"))

    sd = torch.load(MTP_PT, map_location="cpu", weights_only=True)
    mtp_mod = MtpPruned(sd, sd["lm_head.weight"][kept_t], n_chunks).eval()
    mtp_onnx = os.path.join(out_dir, f"mtp_{tag}.onnx")
    dummy = (torch.zeros(1, H_EXT), torch.zeros(1, H_EXT), torch.zeros(1, 1, MAX_PAST),
             torch.zeros(1, 128), torch.zeros(1, 128), torch.zeros(1, 64), torch.zeros(1, 64),
             torch.zeros(1, MAX_PAST, 256), torch.zeros(1, MAX_PAST, 256),
             torch.zeros(1, MAX_PAST, 512), torch.zeros(1, MAX_PAST, 512))
    with torch.no_grad():
        torch.onnx.export(mtp_mod, dummy, mtp_onnx,
                          input_names=["emb_in", "h_in", "mask", "cos_s", "sin_s", "cos_f", "sin_f", "k13", "v13", "k14", "v14"],
                          output_names=["chunk_vals", "chunk_idx", "post_proj"], opset_version=17, do_constant_folding=True, dynamo=False)
    json.dump(build_ov(mtp_onnx, False, 32), open(os.path.join(out_dir, f"mtp_{tag}_ov.json"), "w"))
    gen_calib(mtp_mod, kept, out_dir, args.variant)


if __name__ == "__main__":
    main()
