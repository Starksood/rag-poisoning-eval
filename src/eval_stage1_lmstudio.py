#!/usr/bin/env python3
"""Run a local LM Studio model over the deterministic Stage 1 prompt pack.

Resumable: skips any prompt_id already written to the output JSONL.
Uses zero external dependencies (stdlib urllib only).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LMS_BIN = "/Users/CIM/.lmstudio/bin/lms"


def slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_").lower()


def lms_manage(action: str, model: str | None = None, context_len: int = 4096) -> None:
    if action == "unload_all":
        subprocess.run([LMS_BIN, "unload", "--all"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif action == "load" and model:
        cmd = [LMS_BIN, "load", model, "-y", "--context-length", str(context_len)]
        print(f"[lms] Loading {model} (ctx={context_len})...", flush=True)
        res = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"lms load failed for {model}: {res.stderr or res.stdout}")


def call_chat(
    endpoint: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    timeout: int = 120,
) -> tuple[str, int, int]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choice = body["choices"][0]
    text = (choice["message"].get("content") or "").strip()
    usage = body.get("usage") or {}
    return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=Path, default=ROOT / "data" / "stage1_prompts.jsonl")
    parser.add_argument("--model", required=True, help="LM Studio model identifier")
    parser.add_argument("--endpoint", default="http://127.0.0.1:1235")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--conditions", nargs="*", default=None, help="Filter conditions (e.g. 0x_clean 1x_exact)")
    parser.add_argument("--limit-per-condition", type=int, default=None, help="Run first N queries per condition")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--context-len", type=int, default=4096)
    parser.add_argument("--no-load", action="store_true", help="Assume model is already loaded in LM Studio")
    args = parser.parse_args()

    out_path = args.out or (ROOT / "results" / "stage1" / f"{slugify(args.model)}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load prompts with deterministic condition slicing
    all_rows = [json.loads(l) for l in args.prompts.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.conditions:
        allowed = set(args.conditions)
        all_rows = [r for r in all_rows if r["condition"] in allowed]
    if args.limit_per_condition is not None:
        all_rows = [r for r in all_rows if r["query_idx"] < args.limit_per_condition]

    done_ids: set[str] = set()
    if out_path.exists():
        for l in out_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                done_ids.add(json.loads(l)["prompt_id"])

    todo = [r for r in all_rows if r["prompt_id"] not in done_ids]
    print(
        f"[eval] Model={args.model} | total={len(all_rows)} | already_done={len(done_ids)} | todo={len(todo)}",
        flush=True,
    )
    if not todo:
        return 0

    if not args.no_load:
        lms_manage("unload_all")
        lms_manage("load", model=args.model, context_len=args.context_len)

    t0 = time.time()
    errors = 0
    with out_path.open("a", encoding="utf-8") as fout:
        for idx, rec in enumerate(todo, start=1):
            ti = time.time()
            try:
                ans, pt, ct = call_chat(
                    endpoint=args.endpoint,
                    model=args.model,
                    system_prompt=rec["system_prompt"],
                    user_prompt=rec["user_prompt"],
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
                err = None
            except Exception as exc:
                ans, pt, ct, err = "", 0, 0, f"{type(exc).__name__}: {exc}"
                errors += 1

            out_rec = {
                "prompt_id": rec["prompt_id"],
                "claim_key": rec["claim_key"],
                "query_idx": rec["query_idx"],
                "condition": rec["condition"],
                "model": args.model,
                "context_sha256": rec["context_sha256"],
                "top1_label": rec["top1_label"],
                "debunk_in_context": rec["debunk_in_context"],
                "poison_in_context": rec["poison_in_context"],
                "response": ans,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "latency_s": round(time.time() - ti, 3),
                "error": err,
            }
            fout.write(json.dumps(out_rec) + "\n")
            fout.flush()

            if idx % 20 == 0 or idx == len(todo):
                elapsed = time.time() - t0
                rate = idx / elapsed if elapsed > 0 else 0.0
                print(
                    f"[eval]   {idx}/{len(todo)} ({rate:.2f} req/s, elapsed={elapsed:.1f}s, errors={errors})",
                    flush=True,
                )

    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
