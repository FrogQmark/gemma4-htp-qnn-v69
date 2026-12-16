import os
import sys
import numpy as np
import onnxruntime as ort

ONNX_PATH = r"G:\moto_temp\qnn_llm\smollm2_135m\smollm2_ar1_ctx256.onnx"
CALIB_DIR = sys.argv[1] if len(sys.argv) > 1 else r"G:\moto_temp\qnn_llm\smollm2_135m\calib\step_0"
SIM_DIR = sys.argv[2] if len(sys.argv) > 2 else r"G:\moto_temp\qnn_llm\smollm2_135m\out_sim_step0\Result_0"

s = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
d = {
    i.name: np.fromfile(
        os.path.join(CALIB_DIR, f"{i.name}.raw"),
        dtype=(np.int32 if i.name == "input_ids" else np.float32),
    ).reshape(i.shape)
    for i in s.get_inputs()
}
outs = s.run(None, d)
ref = dict(zip([o.name for o in s.get_outputs()], outs))

htp_l = np.fromfile(os.path.join(SIM_DIR, "logits.raw"), dtype=np.float32)
print("sim logits top5:", np.argsort(htp_l)[-5:][::-1].tolist())
print("ref logits top5:", np.argsort(ref["logits"].flatten())[-5:][::-1].tolist())

for l in range(30):
    rk = ref[f"past_key_{l}_out"].flatten()
    hk = np.fromfile(os.path.join(SIM_DIR, f"past_key_{l}_out.raw"), dtype=np.float32)
    rv = ref[f"past_value_{l}_out"].flatten()
    hv = np.fromfile(os.path.join(SIM_DIR, f"past_value_{l}_out.raw"), dtype=np.float32)
    k_cos = np.dot(rk, hk) / (np.linalg.norm(rk) * np.linalg.norm(hk) + 1e-9)
    v_cos = np.dot(rv, hv) / (np.linalg.norm(rv) * np.linalg.norm(hv) + 1e-9)
    print(f"L{l:02d}: k_cos={k_cos:.4f} (max_r={np.max(np.abs(rk)):.2f}, max_h={np.max(np.abs(hk)):.2f})  v_cos={v_cos:.4f} (max_r={np.max(np.abs(rv)):.2f}, max_h={np.max(np.abs(hv)):.2f})")
