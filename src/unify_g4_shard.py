#!/usr/bin/env python3
"""Unify QNN v2 boundary activation encodings for a Gemma 4 shard across AR=1 and AR=32,
preserving per-graph LPBQ W4 and W16 norm param_encodings.
"""

import argparse
import json
import os

OUT_DIR = r"E:\moto_temp\qnn_tmp\g4_opt"


def v2_to_dict(enc_json_path: str) -> dict[str, dict]:
    with open(enc_json_path, "r") as f:
        data = json.load(f)
    acts = data.get("activation_encodings", [])
    if isinstance(acts, dict):
        # v1 fallback (unused when v2 overrides passed, but handle defensively)
        out = {}
        for k, v in acts.items():
            e = v[0]
            out[k] = {
                "name": k, "bw": int(e["bitwidth"]), "dtype": "int", "enc_type": "PER_TENSOR",
                "is_sym": str(e.get("is_symmetric", "false")).lower() == "true",
                "scale": [float(e["scale"])], "offset": [float(e["offset"])],
            }
        return out
    return {e["name"]: e for e in acts}


def unify_v2(encs: list[dict], name: str) -> dict:
    los, his = [], []
    for e in encs:
        sc = float(e["scale"][0])
        off = float(e["offset"][0])
        bw = int(e.get("bw", 16))
        qmax = float((1 << bw) - 1)
        los.append(off * sc)
        his.append((off + qmax) * sc)
    lo, hi = min(los), max(his)
    if hi <= lo:
        hi = lo + 1e-5
    scale = (hi - lo) / 65535.0
    offset = float(round(lo / scale))
    return {
        "name": name, "bw": 16, "dtype": "int", "enc_type": "PER_TENSOR",
        "is_sym": False, "scale": [scale], "offset": [offset],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True, choices=[1, 2, 3, 4])
    args = ap.parse_args()
    s = args.shard

    mask_s = {"name": "mask_s", "bw": 16, "dtype": "int", "is_sym": False, "enc_type": "PER_TENSOR", "scale": [1000.0 / 65535.0], "offset": [-65535.0]}
    mask_f = {**mask_s, "name": "mask_f"}
    ropes = [
        {"name": nm, "bw": 16, "dtype": "int", "is_sym": False, "enc_type": "PER_TENSOR", "scale": [2.0 / 65535.0], "offset": [-32768.0]}
        for nm in ("cos_s", "sin_s", "cos_f", "sin_f")
    ]

    if s == 1:
        e1 = v2_to_dict(os.path.join(OUT_DIR, "shard1_ar1_q1_encoding.json"))
        e32 = v2_to_dict(os.path.join(OUT_DIR, "shard1_ar32_q1_encoding.json"))
        acts = [
            unify_v2([e1["hidden_in"], e32["hidden_in"]], "hidden_in"),
            unify_v2([e1["ple_in"], e32["ple_in"]], "ple_in"),
            mask_s, mask_f, *ropes,
        ]
        h12 = unify_v2([e1["hidden_out"], e32["hidden_out"]], "hidden_out")
        acts.append(h12)

        shared_kv = {}
        for i in range(15):
            for p_in, p_out in [("pk", "ko"), ("pv", "vo")]:
                ki, ko = f"{p_in}_{i}", f"{p_out}_{i}_out"
                u = unify_v2([e1[ki], e1[ko], e32[ki], e32[ko]], ki)
                acts.append(u)
                acts.append({**u, "name": ko})
                if i in (13, 14):
                    shared_kv[f"{p_in}{i}"] = u

        # Write Shard 2 & 3 shared KV + Shard 2 boundary
        s2_b = [{**h12, "name": "hidden_in"}]
        for src_k, dst_c in [("pk13", "ck13"), ("pv13", "cv13"), ("pk14", "ck14"), ("pv14", "cv14")]:
            s2_b.append({**shared_kv[src_k], "name": src_k})
            s2_b.append({**shared_kv[src_k], "name": dst_c})
        json.dump(shared_kv, open(os.path.join(OUT_DIR, "s1_shared_kv.json"), "w"), indent=2)
        json.dump(s2_b, open(os.path.join(OUT_DIR, "s2_boundary_in.json"), "w"), indent=2)

        for tag in ("shard1_ar1", "shard1_ar32"):
            base = json.load(open(os.path.join(OUT_DIR, f"{tag}_base_ov.json")))
            json.dump({"version": "1.0.0", "activation_encodings": acts, "param_encodings": base["param_encodings"]},
                      open(os.path.join(OUT_DIR, f"{tag}_pass2_ov.json"), "w"))
        print(f"Unified Shard 1: h12 scale={h12['scale'][0]:.6f}", flush=True)

    elif s in (2, 3):
        e1 = v2_to_dict(os.path.join(OUT_DIR, f"shard{s}_ar1_q1_encoding.json"))
        e32 = v2_to_dict(os.path.join(OUT_DIR, f"shard{s}_ar32_q1_encoding.json"))
        b_in = json.load(open(os.path.join(OUT_DIR, f"s{s}_boundary_in.json")))
        h_out_name = f"h{s}{s+1}"
        h_out = unify_v2([e1["hidden_out"], e32["hidden_out"]], "hidden_out")
        ple_u = unify_v2([e1["ple_in"], e32["ple_in"]], "ple_in")
        acts = [*b_in, ple_u, mask_s, mask_f, *ropes, h_out]

        if s == 2:
            shared_kv = json.load(open(os.path.join(OUT_DIR, "s1_shared_kv.json")))
            s3_b = [{**h_out, "name": "hidden_in"}]
            for src_k, dst_c in [("pk13", "ck13"), ("pv13", "cv13"), ("pk14", "ck14"), ("pv14", "cv14")]:
                s3_b.append({**shared_kv[src_k], "name": src_k})
                s3_b.append({**shared_kv[src_k], "name": dst_c})
            json.dump(s3_b, open(os.path.join(OUT_DIR, "s3_boundary_in.json"), "w"), indent=2)
        else:
            s4_b = [{**h_out, "name": "hidden_in"}]
            json.dump(s4_b, open(os.path.join(OUT_DIR, "s4_boundary_in.json"), "w"), indent=2)

        for tag in (f"shard{s}_ar1", f"shard{s}_ar32"):
            base = json.load(open(os.path.join(OUT_DIR, f"{tag}_base_ov.json")))
            json.dump({"version": "1.0.0", "activation_encodings": acts, "param_encodings": base["param_encodings"]},
                      open(os.path.join(OUT_DIR, f"{tag}_pass2_ov.json"), "w"))
        print(f"Unified Shard {s}: {h_out_name} scale={h_out['scale'][0]:.6f}", flush=True)

    elif s == 4:
        b_in = json.load(open(os.path.join(OUT_DIR, "s4_boundary_in.json")))
        base = json.load(open(os.path.join(OUT_DIR, "shard4_argmax_base_ov.json")))
        json.dump({"version": "1.0.0", "activation_encodings": b_in, "param_encodings": base["param_encodings"]},
                  open(os.path.join(OUT_DIR, "shard4_argmax_pass2_ov.json"), "w"))
        print("Unified Shard 4 boundary.", flush=True)


if __name__ == "__main__":
    main()
