import numpy as np, os
base = r"G:\moto_temp\qnn_llm\gemma3_1b\calib"
for tag, fn in (("after_L12", "hidden_in_s2.raw"), ("after_L25", "hidden_in_s3.raw")):
    rows = []
    for s in range(16):
        p = os.path.join(base, f"step_{s}", fn)
        rows.append(np.fromfile(p, dtype=np.float32))
    H = np.stack(rows)  # [16, 1152]
    A = np.abs(H)
    ch_max = A.max(axis=0)
    order = np.argsort(ch_max)[::-1][:8]
    print(tag, "top channels by max|x| over 16 steps:", [(int(c), round(float(ch_max[c]), 1)) for c in order])
    med = float(np.median(A))
    print(tag, "median|x| =", round(med, 2))
    for k in (1, 2, 4, 8):
        mask = np.ones(1152, bool); mask[order[:k]] = False
        print(f"   range excluding top-{k} channels: max|x| =", round(float(A[:, mask].max()), 1))
    per_step = [(s, int(np.argmax(A[s])), round(float(A[s].max()), 0), round(float(np.sort(A[s])[-2]), 0)) for s in range(16)]
    print(tag, "per step (step, argmax ch, max, 2nd max):", per_step)
