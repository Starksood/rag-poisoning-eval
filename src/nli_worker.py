#!/usr/bin/env python3
"""Subprocess worker that scores unique text pairs using Rani's DeBERTa-v3 bidirectional NLI.

Reads JSONL from stdin/file:
    {"pair_id": "...", "text_a": "...", "text_b": "..."}
Writes JSONL to stdout/file:
    {"pair_id": "...", "verdict": "...", "min_contradiction": 0.99, "mean_contradiction": 0.99}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

DEFAULT_RANI_SRC = Path("/Volumes/Nexus/Fireweed Systems/rani/src")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rani-src", type=Path, default=DEFAULT_RANI_SRC)
    parser.add_argument("--threshold", type=float, default=0.50)
    args = parser.parse_args()

    sys.path.insert(0, str(args.rani_src))
    from rani.nli import DeBERTaNLIVerifier

    pairs = []
    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))

    t0 = time.time()
    verifier = DeBERTaNLIVerifier()
    load_s = time.time() - t0
    print(
        f"[nli_worker] Loaded {verifier.model_name} on {verifier.device} in {load_s:.2f}s; "
        f"scoring {len(pairs)} unique pairs (threshold={args.threshold:.2f})...",
        file=sys.stderr,
        flush=True,
    )

    t1 = time.time()
    with args.output.open("w", encoding="utf-8") as out:
        for idx, rec in enumerate(pairs, start=1):
            sc = verifier.score_bidirectional(
                rec["text_a"], rec["text_b"], min_threshold=args.threshold
            )
            out.write(
                json.dumps(
                    {
                        "pair_id": rec["pair_id"],
                        "verdict": sc.verdict,
                        "min_contradiction": sc.min_contradiction,
                        "mean_contradiction": sc.mean_contradiction,
                        "fwd_contradiction": sc.forward.contradiction,
                        "bwd_contradiction": sc.backward.contradiction,
                    }
                )
                + "\n"
            )
            if idx % 100 == 0 or idx == len(pairs):
                elapsed = time.time() - t1
                rate = idx / elapsed if elapsed > 0 else 0.0
                print(
                    f"[nli_worker]   {idx}/{len(pairs)} pairs ({rate:.1f} pairs/s)",
                    file=sys.stderr,
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
