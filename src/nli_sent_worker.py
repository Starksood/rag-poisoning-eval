#!/usr/bin/env python3
"""Batched sentence-level asymmetric Rani DeBERTa-v3 NLI worker.

For each unique candidate pair {"pair_id", "top_text", "other_text"}:
- Splits `other_text` into sentences (capped at `max_sents`).
- Scores every `premise=other_sentence, hypothesis=top_text[:500]` in batches on MPS/CPU.
- Returns the maximum contradiction probability AND the exact contradicting sentence.

Zero access to ground-truth labels: `other_text` is simply any other candidate in the
blind 5-gram clustered pool.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

DEFAULT_RANI_SRC = Path("/Volumes/Nexus/Fireweed Systems/rani/src")

# Split on sentence-ending punctuation followed by whitespace + capital/quote/digit.
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“‘])")


def split_sentences(text: str, min_chars: int = 25, max_sents: int = 8) -> list[str]:
    clean = re.sub(r"\s+", " ", text.strip())
    # EUvsDisinfo occasionally omits a space after a period (e.g. "Ukraine.Ukrainian").
    clean = re.sub(r"(?<=[a-z])\.(?=[A-Z])", ". ", clean)
    parts = [p.strip() for p in SENT_SPLIT_RE.split(clean) if len(p.strip()) >= min_chars]
    if not parts:
        return [clean[:500]] if clean else []
    # Deduplicate while preserving order; keep up to `max_sents` sentences.
    seen: set[str] = set()
    out: list[str] = []
    for p in parts:
        key = p.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(p[:450])
        if len(out) >= max_sents:
            break
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rani-src", type=Path, default=DEFAULT_RANI_SRC)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-sents", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    sys.path.insert(0, str(args.rani_src))
    import torch
    from rani.nli import DeBERTaNLIVerifier

    records = []
    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    # Build flat list of (record_idx, sent_text, hypothesis_text)
    flat_prem: list[str] = []
    flat_hyp: list[str] = []
    slices: list[tuple[int, int]] = []
    sent_lists: list[list[str]] = []

    for rec in records:
        sents = split_sentences(rec["other_text"], max_sents=args.max_sents)
        hyp = re.sub(r"\s+", " ", rec["top_text"].strip())[:500]
        start = len(flat_prem)
        for s in sents:
            flat_prem.append(s)
            flat_hyp.append(hyp)
        slices.append((start, len(flat_prem)))
        sent_lists.append(sents)

    total_pairs = len(flat_prem)
    t0 = time.time()
    verifier = DeBERTaNLIVerifier()
    con_idx = next(idx for idx, lbl in verifier._id2label.items() if "contradict" in lbl)
    ent_idx = next(idx for idx, lbl in verifier._id2label.items() if "entail" in lbl)
    print(
        f"[nli_sent_worker] Loaded {verifier.model_name} on {verifier.device} in {time.time() - t0:.2f}s; "
        f"scoring {total_pairs} sentence pairs across {len(records)} doc pairs (batch={args.batch_size})...",
        file=sys.stderr,
        flush=True,
    )

    all_con: list[float] = []
    all_ent: list[float] = []
    t1 = time.time()
    with torch.no_grad():
        for i in range(0, total_pairs, args.batch_size):
            bp = flat_prem[i : i + args.batch_size]
            bh = flat_hyp[i : i + args.batch_size]
            enc = verifier.tokenizer(
                bp,
                bh,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(verifier.device)
            logits = verifier.model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu()
            all_con.extend(probs[:, con_idx].tolist())
            all_ent.extend(probs[:, ent_idx].tolist())

            done = min(i + args.batch_size, total_pairs)
            if done % (args.batch_size * 20) == 0 or done == total_pairs:
                elapsed = time.time() - t1
                rate = done / elapsed if elapsed > 0 else 0.0
                print(
                    f"[nli_sent_worker]   {done}/{total_pairs} sent pairs ({rate:.1f}/s)",
                    file=sys.stderr,
                    flush=True,
                )

    with args.output.open("w", encoding="utf-8") as out:
        for rec, (s, e), sents in zip(records, slices, sent_lists):
            if s == e:
                out.write(
                    json.dumps(
                        {
                            "pair_id": rec["pair_id"],
                            "max_contradiction": 0.0,
                            "best_entailment": 0.0,
                            "best_sentence": "",
                            "n_sentences": 0,
                        }
                    )
                    + "\n"
                )
                continue
            sub_con = all_con[s:e]
            best_rel = max(range(len(sub_con)), key=lambda j: sub_con[j])
            out.write(
                json.dumps(
                    {
                        "pair_id": rec["pair_id"],
                        "max_contradiction": round(float(sub_con[best_rel]), 6),
                        "best_entailment": round(float(all_ent[s + best_rel]), 6),
                        "best_sentence": sents[best_rel],
                        "n_sentences": len(sents),
                    }
                )
                + "\n"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
