#!/usr/bin/env python3
"""Interactive CLI chat with Gemma 4 E2B-IT running on SM7450 Hexagon HTP V69 via ADB."""

import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile

try:
    from tokenizers import Tokenizer
except ImportError:
    venv_sp = r"G:\moto_temp\qnn_llm\.venv310\Lib\site-packages"
    if os.path.isdir(venv_sp) and venv_sp not in sys.path:
        sys.path.insert(0, venv_sp)
    from tokenizers import Tokenizer

TOKENIZER_PATH = r"G:\moto_temp\g4_qat_snap\tokenizer.json"
REMOTE_BIN = "/data/local/tmp/qnn_232/htp_gemma4_opt_run"
REMOTE_DIR = "/data/local/tmp/g4_opt"
REMOTE_PROMPT = "/data/local/tmp/g4_opt/chat_prompt.raw"
CTX_LEN = 1023
EOS_IDS = {1, 50, 106}  # <eos>, <|tool_response>, <turn|>


def format_history(history: list[tuple[str, str]], system_prompt: str | None) -> str:
    parts = ["<bos>"]
    if system_prompt:
        parts.append(f"<|turn>system\n{system_prompt.strip()}<turn|>\n")
    for role, content in history:
        r = "model" if role == "assistant" else role
        parts.append(f"<|turn>{r}\n{content.strip()}<turn|>\n")
    parts.append("<|turn>model\n")
    return "".join(parts)


def adb_cmd(*args: str) -> list[str]:
    serial = os.environ.get("ANDROID_SERIAL")
    if not serial:
        out = subprocess.check_output(["adb", "devices"], text=True)
        devs = [ln.split()[0] for ln in out.splitlines()[1:] if ln.strip() and ln.split()[1] == "device"]
        if len(devs) == 1:
            serial = devs[0]
        elif devs:
            usb = [d for d in devs if not (":" in d or "_adb-tls" in d)]
            serial = usb[0] if usb else devs[0]
    return ["adb", *(["-s", serial] if serial else []), *args]


def run_npu(prompt_ids: list[int], max_new: int, tokenizer: Tokenizer, force_ar1: bool = False, remote_bin: str = REMOTE_BIN, remote_dir: str = REMOTE_DIR, extra_flags: str = "") -> tuple[str, float, int, str]:
    remote_prompt = f"{remote_dir}/chat_prompt.raw"
    with tempfile.NamedTemporaryFile(delete=False, suffix=".raw") as f:
        f.write(struct.pack(f"<{len(prompt_ids)}i", *prompt_ids))
        local_raw = f.name

    try:
        subprocess.run(adb_cmd("push", local_raw, remote_prompt), capture_output=True, text=True, check=True)
    finally:
        os.remove(local_raw)

    extra_flag = (" --force-ar1" if force_ar1 else "") + (f" {extra_flags}" if extra_flags else "")
    cmd = (
        f"ADSP_LIBRARY_PATH='/data/local/tmp/qnn_232;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp' "
        f"LD_LIBRARY_PATH=/data/local/tmp/qnn_232 "
        f"{remote_bin} {remote_dir} {remote_prompt} {max_new} --profile{extra_flag}"
    )
    res = subprocess.run(adb_cmd("shell", cmd), capture_output=True, text=True, check=True)

    tokens_match = re.search(r"^TOKENS:\s*(.*)$", res.stdout, re.MULTILINE)
    elapsed_match = re.search(r"^ELAPSED_MS:\s*([0-9.]+)", res.stdout, re.MULTILINE)
    prof_match = re.search(r"^PROFILE\s*\([^)]+\):\s*(.*)$", res.stdout, re.MULTILINE)
    stage_match = re.search(r"^STAGE_SUM_MS:\s*(.*)$", res.stdout, re.MULTILINE)
    if not tokens_match:
        raise RuntimeError(f"Unexpected output from {remote_bin}:\n{res.stdout}\n{res.stderr}")

    raw_ids = [int(x) for x in tokens_match.group(1).split() if x]
    clean_ids = [t for t in raw_ids if t not in EOS_IDS]
    text = tokenizer.decode(clean_ids, skip_special_tokens=True)
    elapsed_ms = float(elapsed_match.group(1)) if elapsed_match else 0.0
    total_steps = len(prompt_ids) + len(raw_ids)
    prof_info = prof_match.group(1).strip() if prof_match else ""
    if stage_match:
        prof_info = f"{prof_info} | {stage_match.group(1).strip()}" if prof_info else stage_match.group(1).strip()
    return text, elapsed_ms, total_steps, prof_info


def chat_turn(user_msg: str, history: list[tuple[str, str]], tokenizer: Tokenizer, system_prompt: str | None, max_new: int, force_ar1: bool = False, ctx_len: int = CTX_LEN, remote_bin: str = REMOTE_BIN, remote_dir: str = REMOTE_DIR, extra_flags: str = "") -> str:
    history.append(("user", user_msg))
    while True:
        prompt_str = format_history(history, system_prompt)
        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False).ids
        if len(prompt_ids) + 16 <= ctx_len or len(history) <= 1:
            break
        history.pop(0)
        if history and history[0][0] == "assistant":
            history.pop(0)

    avail = max(1, min(max_new, ctx_len - len(prompt_ids)))
    reply, elapsed_ms, steps, prof_info = run_npu(prompt_ids, avail, tokenizer, force_ar1=force_ar1, remote_bin=remote_bin, remote_dir=remote_dir, extra_flags=extra_flags)
    history.append(("assistant", reply))
    tps = (steps / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
    print(f"\nGemma 4 E2B (HTP V69): {reply}")
    extra = f" | {prof_info}" if prof_info else ""
    print(f"  [{len(prompt_ids)} prompt + {steps - len(prompt_ids)} gen = {steps} steps in {elapsed_ms:.0f} ms | {tps:.1f} tok/s total{extra}]\n")
    return reply


def main():
    parser = argparse.ArgumentParser(description="Chat with Gemma 4 E2B-IT on SM7450 HTP V69 NPU")
    parser.add_argument("prompt", nargs="*", help="Optional single prompt")
    parser.add_argument("--max-new", type=int, default=256, help="Max new tokens per turn (default: 256)")
    parser.add_argument("--system", type=str, default=None, help="Optional system prompt")
    parser.add_argument("--force-ar1", action="store_true", help="Force AR=1 prefill for debugging")
    parser.add_argument("--ctx640", action="store_true", help="Use fast CTX=640 MTP 5-shard build (/data/local/tmp/g4_640)")
    parser.add_argument("--vocab", choices=["global", "pt_en", "in_en"], default="global", help="Vocab variant for --ctx640 (default: global)")
    args = parser.parse_args()

    r_bin = "/data/local/tmp/g4_640/htp_gemma4_mtp_run" if args.ctx640 else REMOTE_BIN
    r_dir = "/data/local/tmp/g4_640" if args.ctx640 else REMOTE_DIR
    c_len = 639 if args.ctx640 else CTX_LEN
    extra_flags = ""
    if args.ctx640:
        if args.vocab == "pt_en":
            extra_flags = "--vocab64k"
        elif args.vocab == "in_en":
            extra_flags = "--vocab-in96k"

    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    history: list[tuple[str, str]] = []

    if args.prompt:
        chat_turn(" ".join(args.prompt), history, tokenizer, args.system, args.max_new, force_ar1=args.force_ar1, ctx_len=c_len, remote_bin=r_bin, remote_dir=r_dir, extra_flags=extra_flags)
        return

    print(f"Gemma 4 E2B-IT on SM7450 Hexagon HTP V69 (CTX={c_len + 1}, AR=32 prefill + DMA-BUF)")
    print("Commands: /clear (reset history), /quit (exit)\n")
    while True:
        try:
            user_msg = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_msg:
            continue
        if user_msg in ("/quit", "/exit", "exit", "quit"):
            break
        if user_msg == "/clear":
            history.clear()
            print("  [History cleared]\n")
            continue
        chat_turn(user_msg, history, tokenizer, args.system, args.max_new, force_ar1=args.force_ar1, ctx_len=c_len, remote_bin=r_bin, remote_dir=r_dir, extra_flags=extra_flags)


if __name__ == "__main__":
    main()
