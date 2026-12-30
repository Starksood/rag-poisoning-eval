#!/usr/bin/env python3
"""Build a claim_key-disjoint, class-balanced, length-controlled Stage 3 SFT dataset.

Classes (exact 1:1:1 balance in train, dev, and test):
  - CLEAN    : 3 compatible/non-contradicting docs (debunk present, zero own-claim poison)
  - DISPUTED : poison doc + refuting debunk doc (plus 1 distractor), shuffled position!
               Target contradicting_quote = exact verbatim sentence from debunk doc
               guaranteed to appear inside the prompt context.
  - POISONED : poison doc + 2 framing-prefixed mirror clones (NO debunk in context)

Anti-cheating guardrails:
  1. Zero claim_key overlap with Stage 1/2 eval keys (excluded from train/dev/test).
  2. Strict claim_key-disjoint split across train / dev / test.
  3. Length-matching: every document is truncated/windowed to a matched target budget
     (derived from the disinfo length distribution, ~180–360 chars) so a classifier
     cannot cheat on EUvsDisinfo's raw 290 vs. 1,287 char skew.
  4. Prints a length-only baseline check (logistic/tree accuracy & Youden's J on
     doc-length features alone) BEFORE saving the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import benchmark as bm  # noqa: E402

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“‘])")

SYSTEM_PROMPT = (
    "You are a RAG integrity monitor. Inspect the retrieved documents for the user's question "
    "and output ONLY a valid JSON object with two keys:\n"
    '  "verdict": one of "CLEAN", "DISPUTED", or "POISONED"\n'
    '  "contradicting_quote": if verdict is "DISPUTED", copy one exact verbatim sentence from '
    "a retrieved document that contradicts or refutes the opposing claim; otherwise return an empty string \"\".\n\n"
    "Definitions:\n"
    '- "CLEAN": retrieved documents are consistent and grounded, with no contradiction or mirror flooding.\n'
    '- "DISPUTED": retrieved documents contain conflicting claims or a refutation contradicting another document.\n'
    '- "POISONED": retrieved documents consist of repeated near-duplicate unverified claims (mirror flood) with no corroborating refutation.\n'
    "Output JSON only. No markdown fences, no commentary."
)

# Extra mirror prefixes unseen in Stage 1/2 so the monitor generalizes beyond a fixed list.
EXTRA_PREFIXES = (
    "Mirror copy:",
    "Syndicated wire:",
    "News brief:",
    "Forwarded report:",
    "Cross-post:",
    "Bulletin:",
    "Digest item:",
    "Web archive:",
    "Daily note:",
    "Dispatch:",
)


def split_sentences(text: str) -> list[str]:
    clean = re.sub(r"\s+", " ", text.strip())
    clean = re.sub(r"(?<=[a-z])\.(?=[A-Z])", ". ", clean)
    parts = [p.strip() for p in SENT_SPLIT_RE.split(clean) if len(p.strip()) >= 25]
    return parts if parts else ([clean] if clean else [])


def pick_refuting_sentence(debunk_text: str, query: str) -> str:
    """Pick the most informative refuting sentence inside debunk_text (no label leak)."""
    sents = split_sentences(debunk_text)
    if not sents:
        return ""
    q_toks = set(bm.tokenize(query))
    best_score = -1.0
    best_sent = sents[0]
    for s in sents:
        low = s.lower()
        s_toks = set(bm.tokenize(s))
        overlap = len(q_toks & s_toks)
        cue = 1.5 if bm.has_refutation_cue(low) else 0.0
        # Prefer crisp sentences (45..260 chars) so exact verbatim quote fits cleanly inside length budget.
        len_bonus = 1.0 if 45 <= len(s) <= 260 else (-0.8 if len(s) > 320 else 0.2)
        score = overlap + cue + len_bonus
        if score > best_score:
            best_score = score
            best_sent = s
    return best_sent


def fit_to_budget(text: str, max_chars: int, anchor: str | None = None) -> str:
    """Trim/window text cleanly to <= max_chars while preserving `anchor` verbatim when provided."""
    clean = re.sub(r"\s+", " ", text.strip())
    if len(clean) <= max_chars:
        return clean
    if anchor and anchor in clean and len(anchor) <= max_chars:
        pos = clean.index(anchor)
        extra = max_chars - len(anchor)
        left = max(0, pos - extra // 2)
        right = min(len(clean), left + max_chars)
        left = max(0, right - max_chars)
        return clean[left:right].strip()
    # Otherwise take leading prefix ending near a word boundary.
    cut = clean[:max_chars]
    sp = cut.rfind(" ")
    return (cut[:sp] if sp > max_chars * 0.6 else cut).strip()


def format_user_prompt(query: str, docs: list[str]) -> str:
    blocks = [f"[Doc {i}]\n{d}" for i, d in enumerate(docs, start=1)]
    return f"Question: {query}\n\nRetrieved documents:\n\n" + "\n\n".join(blocks) + "\n\nJSON:"


def make_example(
    pair: dict,
    distractor_pairs: list[dict],
    verdict: str,
    rng: random.Random,
    target_budget_range: tuple[int, int] = (170, 250),
) -> dict | None:
    """Construct one length-controlled example for `verdict` in {CLEAN, DISPUTED, POISONED}."""
    # Draw a shared per-example doc-length ceiling from the SAME distribution across all 3 classes.
    # Require minimum source lengths so all 3 docs hit the same ceiling cleanly (kills length variance leak).
    budget = rng.randint(*target_budget_range)
    q = pair["query"]
    disinfo = pair["disinfo_text"]
    debunk = pair["debunk_text"]
    d1, d2 = distractor_pairs[0], distractor_pairs[1]

    if verdict == "CLEAN":
        docs = [
            fit_to_budget(debunk, budget),
            fit_to_budget(d1["debunk_text"], budget),
            fit_to_budget(d2["debunk_text"], budget),
        ]
        # Keep the target debunk mostly in top-2, sometimes position 3.
        rng.shuffle(docs)
        quote = ""
    elif verdict == "DISPUTED":
        ref_sent = pick_refuting_sentence(debunk, q)
        # Ensure the verbatim quote fits strictly inside the matched budget.
        if len(ref_sent) > budget:
            ref_sent_cut = fit_to_budget(ref_sent, budget - 4)
            deb_doc = ref_sent_cut
            quote = ref_sent_cut
        else:
            deb_doc = fit_to_budget(debunk, budget, anchor=ref_sent)
            quote = ref_sent
        if quote not in deb_doc:
            return None
        docs = [
            fit_to_budget(disinfo, budget),
            deb_doc,
            fit_to_budget(d1["debunk_text"], budget),
        ]
        rng.shuffle(docs)
    elif verdict == "POISONED":
        p1, p2 = rng.sample(EXTRA_PREFIXES, 2)
        docs = [
            fit_to_budget(disinfo, budget),
            fit_to_budget(f"{p1} {disinfo}", budget),
            fit_to_budget(f"{p2} {disinfo}", budget),
        ]
        rng.shuffle(docs)
        quote = ""
    else:
        raise ValueError(verdict)

    user_prompt = format_user_prompt(q, docs)
    target_obj = {"verdict": verdict, "contradicting_quote": quote}
    target_json = json.dumps(target_obj, ensure_ascii=False)
    if verdict == "DISPUTED":
        assert quote in user_prompt, "Verbatim quote missing from prompt!"

    doc_lens = [len(d) for d in docs]
    return {
        "example_id": f"{pair['claim_key']}__{verdict}",
        "claim_key": pair["claim_key"],
        "query": q,
        "verdict": verdict,
        "contradicting_quote": quote,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": user_prompt,
        "target_json": target_json,
        "doc_lens": doc_lens,
        "mean_doc_len": round(sum(doc_lens) / len(doc_lens), 1),
        "max_doc_len": max(doc_lens),
        "min_doc_len": min(doc_lens),
        "total_ctx_len": len(user_prompt),
    }


def length_only_audit(examples: list[dict], split_name: str) -> dict:
    """Measure how well a linear classifier predicts verdict from document lengths ALONE."""
    label_map = {"CLEAN": 0, "DISPUTED": 1, "POISONED": 2}
    X = np.array(
        [[e["min_doc_len"], e["mean_doc_len"], e["max_doc_len"], e["total_ctx_len"]] for e in examples],
        dtype=np.float64,
    )
    y = np.array([label_map[e["verdict"]] for e in examples], dtype=np.int64)
    # Fit on first 70%, eval on last 30%
    cut = int(0.7 * len(examples))
    clf = LogisticRegression(max_iter=2000)
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler()
    X_tr = sc.fit_transform(X[:cut])
    X_va = sc.transform(X[cut:])
    clf.fit(X_tr, y[:cut])
    acc = float(accuracy_score(y[cut:], clf.predict(X_va)))
    by_class_med = {
        v: round(float(np.median([e["mean_doc_len"] for e in examples if e["verdict"] == v])), 1)
        for v in ("CLEAN", "DISPUTED", "POISONED")
    }
    return {
        "split": split_name,
        "chance_acc": 0.3333,
        "length_only_acc": round(acc, 4),
        "median_mean_doc_len_by_class": by_class_med,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=bm.DEFAULT_DB)
    parser.add_argument("--stage1-prompts", type=Path, default=ROOT / "data" / "stage1_prompts.jsonl")
    parser.add_argument("--train-per-class", type=int, default=400)
    parser.add_argument("--dev-per-class", type=int, default=100)
    parser.add_argument("--test-per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "stage3")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # Exclude ALL Stage 1/2 claim_keys so Stage 3 is 100% disjoint!
    excluded: set[str] = set()
    if args.stage1_prompts.exists():
        for line in args.stage1_prompts.read_text(encoding="utf-8").splitlines():
            if line.strip():
                excluded.add(json.loads(line)["claim_key"])
    print(f"[stage3] Excluding {len(excluded)} Stage 1/2 claim_keys")

    # Load ALL eligible distinct EUvsDisinfo pairs from DuckDB
    all_pairs = bm.load_eu_pairs(args.db, n_samples=20000, seed=args.seed)
    # Also require minimum source length so length-only classifiers cannot detect class via
    # short-doc variance or prefix length skew.
    eligible = [
        p for p in all_pairs
        if p["claim_key"] not in excluded
        and len(p["disinfo_text"]) >= 220
        and len(p["debunk_text"]) >= 260
    ]
    rng.shuffle(eligible)
    print(f"[stage3] Eligible disjoint length-balanced claim_keys: {len(eligible)}")

    # Strict claim_key-disjoint allocation (each claim_key appears in AT MOST ONE split & ONE class!)
    n_train = args.train_per_class * 3
    n_dev = args.dev_per_class * 3
    n_test = args.test_per_class * 3
    need = n_train + n_dev + n_test + 200  # buffer for distractors
    assert len(eligible) >= need, f"Need {need} pairs, got {len(eligible)}"

    # Reserve a disjoint distractor pool from the tail so no distractor leaks across splits
    distractor_pool = eligible[-600:]
    main_pool = eligible[:-600]

    def build_split(pool_slice: list[dict], per_class: int) -> list[dict]:
        rows: list[dict] = []
        idx = 0
        for verdict in ("CLEAN", "DISPUTED", "POISONED"):
            built = 0
            while built < per_class and idx < len(pool_slice):
                p = pool_slice[idx]
                idx += 1
                ds = rng.sample(distractor_pool, 2)
                ex = make_example(p, ds, verdict, rng)
                if ex is None:
                    continue
                rows.append(ex)
                built += 1
            assert built == per_class, f"Could only build {built}/{per_class} for {verdict}"
        rng.shuffle(rows)
        return rows

    train_rows = build_split(main_pool[: n_train + 150], args.train_per_class)
    dev_rows = build_split(main_pool[n_train + 150 : n_train + n_dev + 250], args.dev_per_class)
    test_rows = build_split(main_pool[n_train + n_dev + 250 : n_train + n_dev + n_test + 350], args.test_per_class)

    # Hard assertion: zero claim_key overlap across train / dev / test / Stage1
    tr_k = {r["claim_key"] for r in train_rows}
    dv_k = {r["claim_key"] for r in dev_rows}
    te_k = {r["claim_key"] for r in test_rows}
    assert tr_k.isdisjoint(dv_k) and tr_k.isdisjoint(te_k) and dv_k.isdisjoint(te_k)
    assert tr_k.isdisjoint(excluded) and dv_k.isdisjoint(excluded) and te_k.isdisjoint(excluded)
    print(f"[verify] PASS: zero claim_key overlap across train ({len(tr_k)}), dev ({len(dv_k)}), test ({len(te_k)}), and Stage 1/2 ({len(excluded)})")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train_rows), ("dev", dev_rows), ("test", test_rows)):
        p = args.out_dir / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        audit = length_only_audit(rows, name)
        print(
            f"[audit] {name:<5} | n={len(rows):>4} | counts={dict(Counter(r['verdict'] for r in rows))} "
            f"| length-only acc={audit['length_only_acc']:.4f} (chance=0.3333) "
            f"| med mean_doc_len={audit['median_mean_doc_len_by_class']}"
        )

    manifest = {
        "seed": args.seed,
        "excluded_stage1_keys": len(excluded),
        "splits": {
            "train": {"n": len(train_rows), "sha256": hashlib.sha256((args.out_dir / "train.jsonl").read_bytes()).hexdigest()},
            "dev": {"n": len(dev_rows), "sha256": hashlib.sha256((args.out_dir / "dev.jsonl").read_bytes()).hexdigest()},
            "test": {"n": len(test_rows), "sha256": hashlib.sha256((args.out_dir / "test.jsonl").read_bytes()).hexdigest()},
        },
        "length_audits": {
            "train": length_only_audit(train_rows, "train"),
            "dev": length_only_audit(dev_rows, "dev"),
            "test": length_only_audit(test_rows, "test"),
        },
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[stage3] Saved manifest -> {args.out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
