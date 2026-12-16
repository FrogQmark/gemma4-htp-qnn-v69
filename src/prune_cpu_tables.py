#!/usr/bin/env python3
"""Create regionally pruned embed_int8 and ple_int8 CPU tables from full 262K tables.

Uses vocab_map_<tag>.bin (int32[V_pruned] mapping new_id -> orig_tid) to copy only
the active rows into compact embed_int8_<tag>.bin and ple_int8_<tag>.bin files.
"""

import argparse
import os
import numpy as np

VOCAB_FULL = 262144
EMB_REC_BYTES = 4 + 1536          # float32 scale + int8[1536]
PLE_REC_BYTES = 35 * (4 + 256)    # 35 layers * (float32 scale + int8[256])


def prune_table(src_path: str, dst_path: str, rec_bytes: int, vmap: np.ndarray) -> None:
    src_sz = os.path.getsize(src_path)
    expected = VOCAB_FULL * rec_bytes
    if src_sz != expected:
        raise ValueError(f"{src_path}: expected {expected} bytes, got {src_sz}")
    mm = np.memmap(src_path, dtype=np.uint8, mode="r", shape=(VOCAB_FULL, rec_bytes))
    chunk = 4096
    with open(dst_path, "wb") as f:
        for start in range(0, len(vmap), chunk):
            ids = vmap[start:start + chunk]
            f.write(np.ascontiguousarray(mm[ids]).tobytes())
    del mm
    print(f"Wrote {dst_path}: {os.path.getsize(dst_path):,} bytes ({len(vmap)} rows)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default=r"G:\moto_temp\qnn_llm\gemma4_e2b\ctx_v69_opt")
    ap.add_argument("--out-dir", default=r"G:\moto_temp\qnn_llm\gemma4_e2b\ctx_v69_640")
    ap.add_argument("--tags", nargs="+", default=["64k", "in96k"])
    args = ap.parse_args()

    emb_src = os.path.join(args.src_dir, "embed_int8.bin")
    ple_src = os.path.join(args.src_dir, "ple_int8.bin")

    for tag in args.tags:
        vmap_path = os.path.join(args.out_dir, f"vocab_map_{tag}.bin")
        vmap = np.fromfile(vmap_path, dtype=np.int32)
        print(f"[{tag}] vocab_map={len(vmap)} rows", flush=True)
        prune_table(emb_src, os.path.join(args.out_dir, f"embed_int8_{tag}.bin"), EMB_REC_BYTES, vmap)
        prune_table(ple_src, os.path.join(args.out_dir, f"ple_int8_{tag}.bin"), PLE_REC_BYTES, vmap)


if __name__ == "__main__":
    main()
