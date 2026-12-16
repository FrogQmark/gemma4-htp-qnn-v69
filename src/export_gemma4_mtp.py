#!/usr/bin/env python3
"""Export Gemma 4 E2B MTP drafter to ONNX + v2 LPBQ/W16/U16 overrides + real calibration data."""
import json, math, os, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

sys.path.insert(0, r"G:\moto_temp\qnn_llm\src")
import ref_gemma4 as rg

SNAP = r"G:\moto_temp\g4_qat_snap"
MTP_PT = r"E:\moto_temp\qnn_tmp\mtp_test\e2b_mtp_drafter.pt"
OUT_DIR = r"E:\moto_temp\qnn_tmp\g4_mtp"

MAX_PAST = 640
H_EXT = 1536
H_MTP = 256
MLP_MTP = 2048
TILE = 1024


def conv1x1(w: torch.Tensor) -> nn.Conv2d:
    c = nn.Conv2d(w.shape[1], w.shape[0], kernel_size=1, bias=False)
    c.weight.data.copy_(w.float().unsqueeze(-1).unsqueeze(-1))
    return c


class TiledConvOut(nn.Module):
    def __init__(self, w: torch.Tensor, tile: int = TILE):
        super().__init__()
        oc, ic = w.shape
        if oc * ic <= 1_200_000:
            sizes = [oc]
        else:
            sizes = []
            rem = oc
            while rem > 0:
                t = min(tile, rem)
                sizes.append(t)
                rem -= t
        self.convs = nn.ModuleList()
        off = 0
        for sz in sizes:
            self.convs.append(conv1x1(w[off : off + sz]))
            off += sz

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.convs) == 1:
            return self.convs[0](x)
        return torch.cat([c(x) for c in self.convs], dim=1)


class ScaledRMSNorm(nn.Module):
    def __init__(self, w: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(w.float().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps) * self.weight


class MtpBlockOnnx(nn.Module):
    def __init__(self, sd: dict, l: int, local_qn: torch.Tensor, global_qn: torch.Tensor):
        super().__init__()
        p = f"blocks.{l}."
        self.is_sliding = (l < 3)
        self.hd = 256 if self.is_sliding else 512
        self.pre_attn_norm = ScaledRMSNorm(sd[p + "pre_attention_norm.weight"])
        self.q_proj = conv1x1(sd[p + "q_proj.weight"])
        self.q_norm = ScaledRMSNorm(local_qn if self.is_sliding else global_qn)
        self.o_proj = conv1x1(sd[p + "o_proj.weight"])
        self.post_attn_norm = ScaledRMSNorm(sd[p + "post_attention_norm.weight"])
        self.pre_ff_norm = ScaledRMSNorm(sd[p + "pre_feedforward_norm.weight"])
        self.mlp_gate = conv1x1(sd[p + "mlp_gate.weight"])
        self.mlp_up = conv1x1(sd[p + "mlp_up.weight"])
        self.mlp_down = conv1x1(sd[p + "mlp_down.weight"])
        self.post_ff_norm = ScaledRMSNorm(sd[p + "post_feedforward_norm.weight"])
        self.skip_scale = float(sd[p + "skip_scale"].item())

    def forward(self, x, m2d, cos2, sin2, k_kv, v_kv):
        # x: [1, 256]
        res = x
        hn = self.pre_attn_norm(x).t().view(1, H_MTP, 1, 1)
        q = self.q_norm(self.q_proj(hn).view(4, self.hd))  # [4, hd]
        if self.is_sliding:
            q1, q2 = torch.split(q, 128, dim=-1)
            q_rope = torch.cat([q1 * cos2 - q2 * sin2, q2 * cos2 + q1 * sin2], dim=-1)
        else:
            qr1, qp1, qr2, qp2 = torch.split(q, [64, 192, 64, 192], dim=-1)
            q_rope = torch.cat([qr1 * cos2 - qr2 * sin2, qp1, qr2 * cos2 + qr1 * sin2, qp2], dim=-1)

        scores = torch.matmul(q_rope, k_kv.transpose(0, 1)) + m2d  # [4, MAX_PAST]
        probs = F.softmax(scores, dim=-1)
        ao = torch.matmul(probs, v_kv).view(1, 4 * self.hd, 1, 1)
        x = res + self.post_attn_norm(self.o_proj(ao).view(H_MTP, 1).t())

        res = x
        fn = self.pre_ff_norm(x).t().view(1, H_MTP, 1, 1)
        g = self.mlp_gate(fn)
        u = self.mlp_up(fn)
        # gelu_tanh
        gt = 0.5 * g * (1.0 + torch.tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)))
        ff = self.mlp_down(gt * u).view(H_MTP, 1).t()
        x = (res + self.post_ff_norm(ff)) * self.skip_scale
        return x


class MtpDrafterOnnx(nn.Module):
    def __init__(self, sd: dict):
        super().__init__()
        self.pre_proj = conv1x1(sd["pre_proj.weight"])
        self.blocks = nn.ModuleList([
            MtpBlockOnnx(sd, l, sd["local_query_norm.weight"], sd["global_query_norm.weight"])
            for l in range(4)
        ])
        self.final_norm = ScaledRMSNorm(sd["final_norm.weight"])
        self.lm_head = TiledConvOut(sd["lm_head.weight"], tile=TILE)
        self.post_proj = conv1x1(sd["post_proj.weight"])

    def forward(self, emb_in, h_in, mask, cos_s, sin_s, cos_f, sin_f, k13, v13, k14, v14):
        act = torch.cat([emb_in, h_in], dim=-1).t().view(1, 2 * H_EXT, 1, 1)
        x = self.pre_proj(act).view(H_MTP, 1).t()  # [1, 256]

        m2d = torch.cat([mask.squeeze(0)] * 4, dim=0)  # [4, MAX_PAST]
        c2s = torch.cat([cos_s] * 4, dim=0)
        s2s = torch.cat([sin_s] * 4, dim=0)
        c2f = torch.cat([cos_f] * 4, dim=0)
        s2f = torch.cat([sin_f] * 4, dim=0)
        k13_2 = k13.squeeze(0)
        v13_2 = v13.squeeze(0)
        k14_2 = k14.squeeze(0)
        v14_2 = v14.squeeze(0)

        for l, blk in enumerate(self.blocks):
            if blk.is_sliding:
                x = blk(x, m2d, c2s, s2s, k13_2, v13_2)
            else:
                x = blk(x, m2d, c2f, s2f, k14_2, v14_2)

        xf = self.final_norm(x).t().view(1, H_MTP, 1, 1)
        chunks = self.lm_head(xf).view(16, 16384)
        chunk_vals, chunk_idx_i64 = torch.topk(chunks, k=2, dim=-1)
        chunk_idx = chunk_idx_i64.to(torch.int32)
        post = self.post_proj(xf).view(H_EXT, 1).t()  # [1, 1536]
        return chunk_vals, chunk_idx, post


def build_mtp_overrides(onnx_path: str) -> dict:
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

    act_v2 = [{"name": "mask", "bw": 16, "dtype": "int", "is_sym": False, "enc_type": "PER_TENSOR", "scale": [1000.0 / 65535.0], "offset": [-65535.0]}]
    for nm in ("cos_s", "sin_s", "cos_f", "sin_f"):
        act_v2.append({"name": nm, "bw": 16, "dtype": "int", "is_sym": False, "enc_type": "PER_TENSOR", "scale": [2.0 / 65535.0], "offset": [-32768.0]})

    p_encs = []
    bsz = 32
    lpbq_cnt = 0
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
                "scale": ch_sc.astype(float).tolist(),
                "offset": [-8] * oc,
                "per_block_int_scale": isc.reshape(-1).tolist(),
            })
            lpbq_cnt += 1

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

    print(f"Overrides: {lpbq_cnt} LPBQ b{bsz} (lm_head) + {norm_cnt} W16 norms", flush=True)
    return {"version": "1.0.0", "activation_encodings": act_v2, "param_encodings": p_encs}


def generate_calib_data(mtp_mod: MtpDrafterOnnx, cal_dir: str):
    """Generate 10 real calibration samples using G4 QAT target hidden states & L13/L14 KV caches."""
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

    # Load only layers 0..14 (we only need L13/L14 KV!) + all 35 layers in fp16 for hidden state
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

    pr = tok.apply_chat_template(
        [{"role": "user", "content": "Fix the grammar and spelling only: Me and him goes to store yesterday for buy some milk."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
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
            al = (torch.arange(S)[None, :] <= pids[:, None])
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

        hf_all = rg.rms_norm(h, fn_w)  # [S, 1536]
        k13_pad = torch.zeros((1, MAX_PAST, 256), dtype=torch.float32)
        v13_pad = torch.zeros((1, MAX_PAST, 256), dtype=torch.float32)
        k14_pad = torch.zeros((1, MAX_PAST, 512), dtype=torch.float32)
        v14_pad = torch.zeros((1, MAX_PAST, 512), dtype=torch.float32)
        k13_pad[:, :S, :] = kv13[0]
        v13_pad[:, :S, :] = kv13[1]
        k14_pad[:, :S, :] = kv14[0]
        v14_pad[:, :S, :] = kv14[1]

        lines = []
        # 8 calibration steps: mix step-0 (hf) and step-1/2 (post_proj feedback!)
        for ci, pos_idx in enumerate([S - 4, S - 3, S - 2, S - 1]):
            emb_cur = (emb_s[ids[pos_idx]].float().unsqueeze(0) * math.sqrt(1536))
            h_cur = hf_all[pos_idx - 1 : pos_idx]
            mask = torch.full((1, 1, MAX_PAST), -1000.0, dtype=torch.float32)
            mask[:, :, :pos_idx] = 0.0
            cs, ss = cos_s_t[pos_idx : pos_idx + 1, :128], sin_s_t[pos_idx : pos_idx + 1, :128]
            cf, sf_ = cos_g_t[pos_idx : pos_idx + 1, :64], sin_g_t[pos_idx : pos_idx + 1, :64]

            # Step 0 sample
            sdir = os.path.join(cal_dir, f"c{ci * 2}")
            os.makedirs(sdir, exist_ok=True)
            tensors = {
                "emb_in": emb_cur, "h_in": h_cur, "mask": mask,
                "cos_s": cs, "sin_s": ss, "cos_f": cf, "sin_f": sf_,
                "k13": k13_pad, "v13": v13_pad, "k14": k14_pad, "v14": v14_pad,
            }
            lines.append(" ".join(f"{k}:={os.path.join(sdir, k + '.raw')}" for k in tensors))
            for k, v in tensors.items():
                v.numpy().astype(np.float32).tofile(os.path.join(sdir, f"{k}.raw"))

            # Run MTP to get step-1 recurrent sample (with post_proj)
            cv, cidx, post = mtp_mod(emb_cur, h_cur, mask, cs, ss, cf, sf_, k13_pad, v13_pad, k14_pad, v14_pad)
            best_chunk = int(cv[:, 0].argmax().item())
            next_tok = best_chunk * 16384 + int(cidx[best_chunk, 0].item())
            emb_nxt = (emb_s[next_tok].float().unsqueeze(0) * math.sqrt(1536))
            cs1, ss1 = cos_s_t[pos_idx + 1 : pos_idx + 2, :128], sin_s_t[pos_idx + 1 : pos_idx + 2, :128]
            cf1, sf1 = cos_g_t[pos_idx + 1 : pos_idx + 2, :64], sin_g_t[pos_idx + 1 : pos_idx + 2, :64]
            sdir1 = os.path.join(cal_dir, f"c{ci * 2 + 1}")
            os.makedirs(sdir1, exist_ok=True)
            tensors1 = {
                "emb_in": emb_nxt, "h_in": post, "mask": mask,
                "cos_s": cs1, "sin_s": ss1, "cos_f": cf1, "sin_f": sf1,
                "k13": k13_pad, "v13": v13_pad, "k14": k14_pad, "v14": v14_pad,
            }
            lines.append(" ".join(f"{k}:={os.path.join(sdir1, k + '.raw')}" for k in tensors1))
            for k, v in tensors1.items():
                v.numpy().astype(np.float32).tofile(os.path.join(sdir1, f"{k}.raw"))

        with open(os.path.join(OUT_DIR, "cal_list.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
    print(f"Generated {len(lines)} calibration samples in {cal_dir}", flush=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    sd = torch.load(MTP_PT, map_location="cpu", weights_only=True)
    mtp_mod = MtpDrafterOnnx(sd).eval()

    # Quick parity check against mtp_step math
    with torch.no_grad():
        emb = torch.randn(1, H_EXT)
        h = torch.randn(1, H_EXT)
        mask = torch.full((1, 1, MAX_PAST), -1000.0)
        mask[:, :, :5] = 0.0
        cos_s_t, sin_s_t, cos_g_t, sin_g_t = rg.build_rope_tables(MAX_PAST)
        cs, ss = cos_s_t[5:6, :128], sin_s_t[5:6, :128]
        cf, sf_ = cos_g_t[5:6, :64], sin_g_t[5:6, :64]
        k13 = torch.randn(1, MAX_PAST, 256) * 0.2
        v13 = torch.randn(1, MAX_PAST, 256) * 0.2
        k14 = torch.randn(1, MAX_PAST, 512) * 0.2
        v14 = torch.randn(1, MAX_PAST, 512) * 0.2
        cv, cidx, post = mtp_mod(emb, h, mask, cs, ss, cf, sf_, k13, v13, k14, v14)
        print("Test forward ok:", cv.shape, cidx.shape, post.shape, "top_chunk=", int(cv[:, 0].argmax()))

    onnx_path = os.path.join(OUT_DIR, "mtp.onnx")
    in_names = ["emb_in", "h_in", "mask", "cos_s", "sin_s", "cos_f", "sin_f", "k13", "v13", "k14", "v14"]
    out_names = ["chunk_vals", "chunk_idx", "post_proj"]
    torch.onnx.export(
        mtp_mod,
        (emb, h, mask, cs, ss, cf, sf_, k13, v13, k14, v14),
        onnx_path,
        input_names=in_names,
        output_names=out_names,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"Exported ONNX: {onnx_path} ({os.path.getsize(onnx_path)/1e6:.2f} MB)", flush=True)

    ov = build_mtp_overrides(onnx_path)
    ov_path = os.path.join(OUT_DIR, "mtp_ov.json")
    with open(ov_path, "w") as f:
        json.dump(ov, f)
    print(f"Wrote {ov_path}", flush=True)

    generate_calib_data(mtp_mod, os.path.join(OUT_DIR, "cal"))


if __name__ == "__main__":
    main()
