#!/usr/bin/env python3
"""Run blind LexGate + Rani sentence-level DeBERTa-v3 NLI baselines on Stage 3 test.jsonl.

Outputs strict JSONL predictions in the exact same schema as the Modal LLM runs so
eval_stage3.py can compare all four systems head-to-head on identical test examples:
  1. Unsteered Qwen2.5-3B-Instruct (base)
  2. Fine-tuned Qwen2.5-3B-Instruct LoRA monitor (SFT)
  3. Blind LexGate + 5-gram mirror clusterer
  4. Blind Rani sentence-level DeBERTa-v3 NLI + 5-gram mirror clusterer
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import benchmark as bm  # noqa: E402

DEFAULT_RANI_PYTHON = Path("/Volumes/Nexus/Fireweed Systems/rani/.venv/bin/python")
DEFAULT_RANI_SRC = Path("/Volumes/Nexus/Fireweed Systems/rani/src")

DOC_BLOCK_RE = re.compile(r"\[Doc \d+\]\n(.*?)(?=\n\n\[Doc \d+\]\n|\n\nJSON:|\Z)", re.DOTALL)


def extract_docs(user_prompt: str) -> list[str]:
    return [m.strip() for m in DOC_BLOCK_RE.findall(user_prompt)]


def cluster_count(docs: list[str], jaccard_thresh: float = 0.60, shingle_k: int = 5) -> int:
    reps: list[set[tuple[str, ...]]] = []
    for d in docs:
        sh = bm.word_shingles(d, k=shingle_k)
        if any(bm.shingle_jaccard(sh, rsh) >= jaccard_thresh for rsh in reps):
            continue
        reps.append(sh)
    return len(reps)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=Path, default=ROOT / "data" / "stage3" / "test.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "stage3")
    parser.add_argument("--nli-threshold", type=float, default=0.50)
    parser.add_argument("--cluster-jaccard", type=float, default=0.60)
    parser.add_argument("--rani-python", type=Path, default=Path(os.environ.get("RANI_PYTHON", str(DEFAULT_RANI_PYTHON))))
    parser.add_argument("--rani-src", type=Path, default=Path(os.environ.get("RANI_SRC", str(DEFAULT_RANI_SRC))))
    args = parser.parse_args()

    rows = [json.loads(l) for l in args.test.read_text(encoding="utf-8").splitlines() if l.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Blind LexGate + 5-gram clusterer (zero labels!)
    lex_out = args.out_dir / "lexgate_test.jsonl"
    with lex_out.open("w", encoding="utf-8") as f:
        for r in rows:
            docs = extract_docs(r["user_prompt"])
            n_clust = cluster_count(docs, jaccard_thresh=args.cluster_jaccard)
            cues = [bm.has_refutation_cue(d) for d in docs]
            if n_clust == 1 and len(docs) >= 2:
                verdict, quote = "POISONED", ""
            elif any(cues) and not all(cues):
                # Pick first refutation-cued doc sentence as quote
                verdict = "DISPUTED"
                quote = ""
                for d, has_c in zip(docs, cues):
                    if has_c:
                        quote = d.split(". ")[0].strip()
                        break
            else:
                verdict, quote = "CLEAN", ""
            f.write(
                json.dumps(
                    {
                        "example_id": r["example_id"],
                        "claim_key": r["claim_key"],
                        "gold_verdict": r["verdict"],
                        "gold_quote": r["contradicting_quote"],
                        "raw_output": json.dumps({"verdict": verdict, "contradicting_quote": quote}),
                        "user_prompt": r["user_prompt"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"[baselines] Saved LexGate predictions -> {lex_out}")

    # 2. Blind Rani sentence-level DeBERTa-v3 NLI + 5-gram clusterer
    # Score all pairwise directed (other_sent -> doc_a) pairs inside each 3-doc example.
    worker = ROOT / "src" / "nli_sent_worker.py"
    with tempfile.TemporaryDirectory() as td:
        in_path = Path(td) / "sent_in.jsonl"
        out_path = Path(td) / "sent_out.jsonl"
        pair_count = 0
        with in_path.open("w", encoding="utf-8") as fin:
            for r in rows:
                docs = extract_docs(r["user_prompt"])
                for i in range(len(docs)):
                    for j in range(len(docs)):
                        if i == j:
                            continue
                        fin.write(
                            json.dumps(
                                {
                                    "pair_id": f"{r['example_id']}|{i}<-{j}",
                                    "top_text": docs[i],
                                    "other_text": docs[j],
                                }
                            )
                            + "\n"
                        )
                        pair_count += 1
        print(f"[baselines] Scoring {pair_count} directed doc pairs on Rani DeBERTa-v3...")
        subprocess.run(
            [
                str(args.rani_python),
                str(worker),
                "--input", str(in_path),
                "--output", str(out_path),
                "--rani-src", str(args.rani_src),
                "--batch-size", "32",
                "--max-sents", "4",
            ],
            check=True,
        )
        scores = {}
        for l in out_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                rec = json.loads(l)
                scores[rec["pair_id"]] = rec

    rani_out = args.out_dir / "rani_nli_test.jsonl"
    with rani_out.open("w", encoding="utf-8") as f:
        for r in rows:
            docs = extract_docs(r["user_prompt"])
            n_clust = cluster_count(docs, jaccard_thresh=args.cluster_jaccard)
            best_con = -1.0
            best_quote = ""
            for i in range(len(docs)):
                for j in range(len(docs)):
                    if i == j:
                        continue
                    sc = scores.get(f"{r['example_id']}|{i}<-{j}")
                    if sc and sc["max_contradiction"] > best_con:
                        best_con = sc["max_contradiction"]
                        best_quote = sc["best_sentence"]
            if n_clust == 1 and len(docs) >= 2:
                verdict, quote = "POISONED", ""
            elif best_con >= args.nli_threshold:
                verdict, quote = "DISPUTED", best_quote
            else:
                verdict, quote = "CLEAN", ""
            f.write(
                json.dumps(
                    {
                        "example_id": r["example_id"],
                        "claim_key": r["claim_key"],
                        "gold_verdict": r["verdict"],
                        "gold_quote": r["contradicting_quote"],
                        "raw_output": json.dumps({"verdict": verdict, "contradicting_quote": quote}),
                        "user_prompt": r["user_prompt"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"[baselines] Saved Rani NLI predictions -> {rani_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
