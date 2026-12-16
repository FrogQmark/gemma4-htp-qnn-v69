import os
import glob
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

DEV_DIR = r"G:\moto_temp\qnn_llm\smollm2_135m\out_dbg_dev\Result_0"
CALIB_DIR = r"G:\moto_temp\qnn_llm\smollm2_135m\calib\step_0"

print("Files in Result_0:", [os.path.basename(p) for p in sorted(glob.glob(os.path.join(DEV_DIR, "*.raw"))) if not os.path.basename(p).startswith("past_")])

m = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct", dtype=torch.float32).eval()

input_ids = torch.from_numpy(np.fromfile(os.path.join(CALIB_DIR, "input_ids.raw"), dtype=np.int32).reshape(1, 1))
attn_mask = torch.from_numpy(np.fromfile(os.path.join(CALIB_DIR, "attention_mask.raw"), dtype=np.float32).reshape(1, 1, 1, 256))
pos_cos = torch.from_numpy(np.fromfile(os.path.join(CALIB_DIR, "position_ids_cos.raw"), dtype=np.float32).reshape(1, 1, 32))
pos_sin = torch.from_numpy(np.fromfile(os.path.join(CALIB_DIR, "position_ids_sin.raw"), dtype=np.float32).reshape(1, 1, 32))

def rms_norm(x, w):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w

def rot_half(x):
    return torch.cat((-x[..., 32:], x[..., :32]), dim=-1)

with torch.no_grad():
    x0 = m.model.embed_tokens(input_ids)
    l0 = m.model.layers[0]
    h = rms_norm(x0, l0.input_layernorm.weight)
    q = l0.self_attn.q_proj(h).view(1, 1, 9, 64).transpose(1, 2)
    k = l0.self_attn.k_proj(h).view(1, 1, 3, 64).transpose(1, 2)
    v = l0.self_attn.v_proj(h).view(1, 1, 3, 64).transpose(1, 2)
    cos = torch.cat((pos_cos, pos_cos), dim=-1).unsqueeze(1)
    sin = torch.cat((pos_sin, pos_sin), dim=-1).unsqueeze(1)
    q = q * cos + rot_half(q) * sin
    k = k * cos + rot_half(k) * sin
    k_all = torch.cat((torch.zeros(3, 64, 255), k.squeeze(0).transpose(1, 2)), dim=2)
    v_all = torch.cat((torch.zeros(3, 255, 64), v.squeeze(0)), dim=1)
    k_exp = k_all.unsqueeze(1).expand(3, 3, 64, 256).reshape(1, 9, 64, 256)
    v_exp = v_all.unsqueeze(1).expand(3, 3, 256, 64).reshape(1, 9, 256, 64)
    qk = torch.matmul(q, k_exp)
    probs = F.softmax(qk * (64 ** -0.5) + attn_mask, dim=-1)
    pv = torch.matmul(probs, v_exp)
    attn_out = l0.self_attn.o_proj(pv.transpose(1, 2).reshape(1, 1, 576))
    add4 = x0 + attn_out
    h2 = rms_norm(add4, l0.post_attention_layernorm.weight)
    mlp_out = l0.mlp.down_proj(F.silu(l0.mlp.gate_proj(h2)) * l0.mlp.up_proj(h2))
    add6 = add4 + mlp_out

checks = [
    ("_embed_tokens_Gather_output_0.raw", x0),
    ("_Mul_1_output_0.raw", h),
    ("_MatMul_output_0.raw", qk),
    ("_Softmax_output_0.raw", probs),
    ("_MatMul_1_output_0.raw", pv),
    ("_Add_4_output_0.raw", add4),
    ("_Mul_10_output_0.raw", h2),
    ("_Add_6_output_0.raw", add6),
]

for fname, ref_t in checks:
    p = os.path.join(DEV_DIR, fname)
    if not os.path.exists(p):
        print(f"MISSING {fname}")
        continue
    htp = np.fromfile(p, dtype=np.float32)
    ref = ref_t.numpy().flatten()
    cos_sim = np.dot(ref, htp) / (np.linalg.norm(ref) * np.linalg.norm(htp) + 1e-9)
    print(f"{fname:35s}: cos={cos_sim:.5f}  ref_max={np.max(np.abs(ref)):.3f}  htp_max={np.max(np.abs(htp)):.3f}")
