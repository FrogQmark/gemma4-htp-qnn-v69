import os
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

DEV = r"G:\moto_temp\qnn_llm\smollm2_135m\out_dbg_nt8_dev\Result_0"
CAL = r"G:\moto_temp\qnn_llm\smollm2_135m\calib\step_3"

m = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct", dtype=torch.float32).eval()
iid = torch.from_numpy(np.fromfile(os.path.join(CAL, "input_ids.raw"), np.int32).reshape(1, 1))
am = torch.from_numpy(np.fromfile(os.path.join(CAL, "attention_mask.raw"), np.float32).reshape(1, 1, 256))
pc = torch.from_numpy(np.fromfile(os.path.join(CAL, "position_ids_cos.raw"), np.float32).reshape(1, 1, 32))
ps = torch.from_numpy(np.fromfile(os.path.join(CAL, "position_ids_sin.raw"), np.float32).reshape(1, 1, 32))
pk = torch.from_numpy(np.fromfile(os.path.join(CAL, "past_key_0_in.raw"), np.float32).reshape(3, 64, 255))
pv = torch.from_numpy(np.fromfile(os.path.join(CAL, "past_value_0_in.raw"), np.float32).reshape(3, 255, 64))

with torch.no_grad():
    x = m.model.embed_tokens(iid)
    l0 = m.model.layers[0]
    h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * l0.input_layernorm.weight
    q = l0.self_attn.q_proj(h).reshape(9, 1, 64)
    k = l0.self_attn.k_proj(h).reshape(3, 1, 64)
    v = l0.self_attn.v_proj(h).reshape(3, 1, 64)
    cos = torch.cat((pc, pc), -1)
    sin = torch.cat((ps, ps), -1)
    q = q * cos + torch.cat((-q[..., 32:], q[..., :32]), -1) * sin
    k = k * cos + torch.cat((-k[..., 32:], k[..., :32]), -1) * sin
    ka = torch.cat((pk, k.transpose(1, 2)), 2)
    va = torch.cat((pv, v), 1)
    q3 = q.reshape(3, 3, 64)
    qks = [torch.matmul(q3[i], ka[i]) for i in range(3)]
    qk = torch.stack(qks, 0) * (64 ** -0.5)
    pr = F.softmax(qk.reshape(1, 9, 256) + am, -1)
    p3 = pr.reshape(3, 3, 256)
    pvs = [torch.matmul(p3[i], va[i]) for i in range(3)]
    pvo = torch.stack(pvs, 0)
    ao = l0.self_attn.o_proj(pvo.reshape(9, 1, 64).transpose(0, 1).reshape(1, 1, 576))
    a4 = x + ao

checks = [
    ("_MatMul_output_0.raw", qks[0]),
    ("_MatMul_1_output_0.raw", qks[1]),
    ("_MatMul_2_output_0.raw", qks[2]),
    ("_Softmax_output_0.raw", pr),
    ("_MatMul_3_output_0.raw", pvs[0]),
    ("_MatMul_4_output_0.raw", pvs[1]),
    ("_MatMul_5_output_0.raw", pvs[2]),
    ("_Add_4_output_0.raw", a4),
]
for fn, rt in checks:
    ref = rt.numpy().flatten()
    htp = np.fromfile(os.path.join(DEV, fn), np.float32)
    c = np.dot(ref, htp) / (np.linalg.norm(ref) * np.linalg.norm(htp) + 1e-9)
    print(f"{fn:25s}: cos={c:.5f}  ref_max={np.max(np.abs(ref)):.3f}  htp_max={np.max(np.abs(htp)):.3f}")
