# Gemma 4 E2B MTP on Qualcomm Hexagon HTP V69 (QNN 2.32)

Independent, open-source export, quantization, and on-device runtime for **Gemma 4 E2B** on **Qualcomm Hexagon HTP V69** (compatible with all V69 SoCs—e.g. Snapdragon 7 Gen 1 / `SM7450` with 2 MB VTCM, or Snapdragon 8 Gen 1 / `SM8450` & 8+ Gen 1 / `SM8475` with 8 MB VTCM) using **QNN 2.32**, `AR=4` Multi-Token Prediction (MTP) speculative decoding with `TopK(k=2)` margin gating (`--mtp 3 --mtp-margin 1.0`), and regional vocabulary pruning.

Designed as a clean, standalone on-device LLM backend (capable of backing custom Android ROM on-device AI services—such as replacing proprietary OEM language-model backends—without shipping any proprietary OEM binaries or code).

> **Distribution & SoC Note:** Pre-compiled QNN context binaries (`shard*.bin`, `mtp*.bin`) and packed CPU assets (`embed_int8.bin`, `ple_int8.bin`, `ple_cpu.bin`, `g4_tok.bin`, `final_norm.bin`, `vocab_map_*.bin`) are ~1.15–1.3 GB per pack and are distributed via **GitHub Releases**, not tracked in git. Prebuilt binaries in Releases are compiled with `vtcm_mb: 2` specifically for `SM7450` (and will also run on any higher-tier V69 SoC); to unlock 8 MB VTCM on flagship V69 chips (e.g. Snapdragon 8 Gen 1), recompile with `-VtcmMb 8` in `src/compile_gemma4_640.ps1` (or set `"vtcm_mb": 8` in `src/htp_ext_g4_*.json`).

## Regional Packs (`ctx=640`, `--mtp 3 --mtp-margin 1.0`)

| Pack | Vocab Size | Pack Size (Pruned) | JSON / Structured | Open-Ended (`sky`) | Notes |
| --- | --- | --- | --- | --- | --- |
| `pt_en` | 65,536 (`4 × 16,384`) | ~1.90 GB (`1.77 GiB`) | 9.21–9.60 tok/s | 8.47 tok/s | Portuguese + English |
| `in_en` | 98,304 (`6 × 16,384`) | ~2.28 GB (`2.12 GiB`) | 9.87 tok/s | 8.18 tok/s | All 34,209 Indian script tokens + ~64K English/ASCII (`hindi`: 6.72 tok/s) |
| `global` | 262,144 (`16 × 16,384`) | ~4.18 GB (`3.89 GiB`) | 8.55–8.72 tok/s | 6.78–6.88 tok/s | Full unpruned Gemma 4 vocabulary (`hindi`: 5.47 tok/s) |

## Repository Layout

- `src/export_gemma4_640.py`, `src/export_gemma4_mtp.py`, `src/export_gemma4_prune64k.py` — QNN graph export, MTP head, and regional vocab pruning
- `src/compile_gemma4_640.ps1`, `src/htp_backend_*.json`, `src/htp_ext_*.json` — QNN HTP V69 context-binary compilation configs
- `src/pack_g4_assets.py`, `src/prune_cpu_tables.py` — Packs `embed_int8.bin`, `ple_int8.bin`, `ple_cpu.bin`, `g4_tok.bin` (`4TOK`), and regional pruned CPU tables (`*_64k.bin`, `*_in96k.bin`)
- `src/htp_gemma4_mtp_run.c` — Standalone Android CLI runner (`AR=4` verify + MTP drafting + `--vocab64k` / `--vocab-in96k`)
- `chat_gemma4.py` — Interactive ADB chat wrapper (`--ctx640 --vocab {global,pt_en,in_en}`)

## Building the CLI Runner (`htp_gemma4_mtp_run`)

```powershell
clang --target=aarch64-linux-android31 -O2 `
  -I <QAIRT_2.32>\include\QNN `
  -L <android_libs> -lc -lm -ldl `
  src\htp_gemma4_mtp_run.c -o htp_gemma4_mtp_run
```

## Licensing

- **Source code** in this repository and **Gemma 4 E2B** weights / Model Derivatives (including pre-compiled packs in GitHub Releases) are licensed under the **Apache License 2.0** ([LICENSE](LICENSE)). See [NOTICE](NOTICE).
- **Qualcomm QAIRT / QNN SDK** libraries are not included in this repository.
