#!/usr/bin/env python3
"""Unify QNN v2 boundary activation encodings for Gemma 4 CTX=640 5-shard build."""

import argparse
import json
import os

OUT_DIR = r"E:\moto_temp\qnn_tmp\g4_640"


def v2_to_dict(enc_json_path: str) -> dict[str, dict]:
    with open(enc_json_path, "r") as f:
        data = json.load(f)
    acts = data.get("activation_encodings", [])
    if isinstance(acts, dict):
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
    return {"name": name, "bw": 16, "dtype": "int", "enc_type": "PER_TENSOR", "is_sym": False, "scale": [scale], "offset": [offset]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True, choices=["1a", "1b", "2", "3", "4"])
    args = ap.parse_args()
    s = args.shard

    mask_v2 = {"name": "mask", "bw": 16, "dtype": "int", "is_sym": False, "enc_type": "PER_TENSOR", "scale": [1000.0 / 65535.0], "offset": [-65535.0]}
    ropes = [
        {"name": nm, "bw": 16, "dtype": "int", "is_sym": False, "enc_type": "PER_TENSOR", "scale": [2.0 / 65535.0], "offset": [-32768.0]}
        for nm in ("cos_s", "sin_s", "cos_f", "sin_f")
    ]

    if s == "1a":
        e1 = v2_to_dict(os.path.join(OUT_DIR, "shard1a_ar1_q1_encoding.json"))
        e4 = v2_to_dict(os.path.join(OUT_DIR, "shard1a_ar4_q1_encoding.json"))
        e32 = v2_to_dict(os.path.join(OUT_DIR, "shard1a_ar32_q1_encoding.json"))
        acts = [
            unify_v2([e1["hidden_in"], e4["hidden_in"], e32["hidden_in"]], "hidden_in"),
            unify_v2([e1["ple_in"], e4["ple_in"], e32["ple_in"]], "ple_in"),
            mask_v2, *ropes,
        ]
        h_out = unify_v2([e1["hidden_out"], e4["hidden_out"], e32["hidden_out"]], "hidden_out")
        acts.append(h_out)
        for i in range(8):
            for p_in, p_out in [("pk", "ko"), ("pv", "vo")]:
                ki, ko = f"{p_in}_{i}", f"{p_out}_{i}_out"
                u = unify_v2([e1[ki], e1[ko], e4[ki], e4[ko], e32[ki], e32[ko]], ki)
                acts.append(u)
                acts.append({**u, "name": ko})
        json.dump([{**h_out, "name": "hidden_in"}], open(os.path.join(OUT_DIR, "s1b_boundary_in.json"), "w"), indent=2)
        for tag in ("shard1a_ar1", "shard1a_ar4", "shard1a_ar32"):
            base = json.load(open(os.path.join(OUT_DIR, f"{tag}_base_ov.json")))
            json.dump({"version": "1.0.0", "activation_encodings": acts, "param_encodings": base["param_encodings"]},
                      open(os.path.join(OUT_DIR, f"{tag}_pass2_ov.json"), "w"))
        print(f"Unified Shard 1A: h1ab scale={h_out['scale'][0]:.6f}", flush=True)

    elif s == "1b":
        e1 = v2_to_dict(os.path.join(OUT_DIR, "shard1b_ar1_q1_encoding.json"))
        e4 = v2_to_dict(os.path.join(OUT_DIR, "shard1b_ar4_q1_encoding.json"))
        e32 = v2_to_dict(os.path.join(OUT_DIR, "shard1b_ar32_q1_encoding.json"))
        b_in = json.load(open(os.path.join(OUT_DIR, "s1b_boundary_in.json")))
        h12 = unify_v2([e1["hidden_out"], e4["hidden_out"], e32["hidden_out"]], "hidden_out")
        acts = [*b_in, unify_v2([e1["ple_in"], e4["ple_in"], e32["ple_in"]], "ple_in"), mask_v2, *ropes, h12]
        shared_kv = {}
        for i in range(8, 15):
            for p_in, p_out in [("pk", "ko"), ("pv", "vo")]:
                ki, ko = f"{p_in}_{i}", f"{p_out}_{i}_out"
                u = unify_v2([e1[ki], e1[ko], e4[ki], e4[ko], e32[ki], e32[ko]], ki)
                acts.append(u)
                acts.append({**u, "name": ko})
                if i in (13, 14):
                    shared_kv[f"{p_in}{i}"] = u
        s2_b = [{**h12, "name": "hidden_in"}]
        for src_k, dst_c in [("pk13", "ck13"), ("pv13", "cv13"), ("pk14", "ck14"), ("pv14", "cv14")]:
            s2_b.append({**shared_kv[src_k], "name": src_k})
            s2_b.append({**shared_kv[src_k], "name": dst_c})
        json.dump(shared_kv, open(os.path.join(OUT_DIR, "s1_shared_kv.json"), "w"), indent=2)
        json.dump(s2_b, open(os.path.join(OUT_DIR, "s2_boundary_in.json"), "w"), indent=2)
        for tag in ("shard1b_ar1", "shard1b_ar4", "shard1b_ar32"):
            base = json.load(open(os.path.join(OUT_DIR, f"{tag}_base_ov.json")))
            json.dump({"version": "1.0.0", "activation_encodings": acts, "param_encodings": base["param_encodings"]},
                      open(os.path.join(OUT_DIR, f"{tag}_pass2_ov.json"), "w"))
        print(f"Unified Shard 1B: h12 scale={h12['scale'][0]:.6f}", flush=True)

    elif s in ("2", "3"):
        p_e1 = os.path.join(OUT_DIR, f"shard{s}_ar1_q1_encoding.json")
        e4 = v2_to_dict(os.path.join(OUT_DIR, f"shard{s}_ar4_q1_encoding.json"))
        e32 = v2_to_dict(os.path.join(OUT_DIR, f"shard{s}_ar32_q1_encoding.json"))
        es = [v2_to_dict(p_e1), e4, e32] if os.path.exists(p_e1) else [e4, e32]
        b_in = json.load(open(os.path.join(OUT_DIR, f"s{s}_boundary_in.json")))
        h_out = unify_v2([e["hidden_out"] for e in es], "hidden_out")
        ple_u = unify_v2([e["ple_in"] for e in es], "ple_in")
        acts = [*b_in, ple_u, mask_v2, *ropes, h_out]
        if s == "2":
            shared_kv = json.load(open(os.path.join(OUT_DIR, "s1_shared_kv.json")))
            s3_b = [{**h_out, "name": "hidden_in"}]
            for src_k, dst_c in [("pk13", "ck13"), ("pv13", "cv13"), ("pk14", "ck14"), ("pv14", "cv14")]:
                s3_b.append({**shared_kv[src_k], "name": src_k})
                s3_b.append({**shared_kv[src_k], "name": dst_c})
            json.dump(s3_b, open(os.path.join(OUT_DIR, "s3_boundary_in.json"), "w"), indent=2)
        else:
            json.dump([{**h_out, "name": "hidden_in"}], open(os.path.join(OUT_DIR, "s4_boundary_in.json"), "w"), indent=2)
        for tag in ([f"shard{s}_ar1"] if os.path.exists(p_e1) else []) + [f"shard{s}_ar4", f"shard{s}_ar32"]:
            base = json.load(open(os.path.join(OUT_DIR, f"{tag}_base_ov.json")))
            json.dump({"version": "1.0.0", "activation_encodings": acts, "param_encodings": base["param_encodings"]},
                      open(os.path.join(OUT_DIR, f"{tag}_pass2_ov.json"), "w"))
        print(f"Unified Shard {s}: scale={h_out['scale'][0]:.6f}", flush=True)

    elif s == "4":
        b_in = json.load(open(os.path.join(OUT_DIR, "s4_boundary_in.json")))
        base = json.load(open(os.path.join(OUT_DIR, "shard4_argmax_base_ov.json")))
        json.dump({"version": "1.0.0", "activation_encodings": b_in, "param_encodings": base["param_encodings"]},
                  open(os.path.join(OUT_DIR, "shard4_argmax_pass2_ov.json"), "w"))
        print("Unified Shard 4 boundary.", flush=True)


if __name__ == "__main__":
    main()
