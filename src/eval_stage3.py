#!/usr/bin/env python3
"""Head-to-head evaluator for Stage 3 RAG integrity monitor vs. baselines.

Compares on identical claim_key-disjoint test.jsonl (n=300, length-only acc=0.3333):
  - Valid JSON rate
  - Exact 3-class accuracy & macro-F1
  - Per-class recall (CLEAN, DISPUTED, POISONED)
  - CLEAN false-alarm rate (CLEAN -> DISPUTED or POISONED)
  - Verbatim span grounding rate (quote != "" and quote in user_prompt)
  - Confusion matrix + 15-20 audited error samples
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["CLEAN", "DISPUTED", "POISONED"]
JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_output(raw: str) -> tuple[bool, str, str]:
    raw = (raw or "").strip()
    # Strip optional markdown code fences if base model emits them.
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    m = JSON_BLOCK_RE.search(raw)
    if not m:
        return False, "INVALID", ""
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return False, "INVALID", ""
    verdict = str(obj.get("verdict") or "").strip().upper()
    quote = str(obj.get("contradicting_quote") or "").strip()
    if verdict not in CLASSES:
        return False, "INVALID", quote
    return True, verdict, quote


def evaluate_file(path: Path, audit_errors: int = 18) -> tuple[dict, list[dict]]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(rows)
    valid_json = 0
    y_true, y_pred = [], []
    disp_pred_cnt = 0
    disp_grounded_cnt = 0
    errors: list[dict] = []

    for r in rows:
        ok, pred, quote = parse_json_output(r["raw_output"])
        if ok:
            valid_json += 1
        gold = r["gold_verdict"]
        y_true.append(gold)
        y_pred.append(pred if ok else "INVALID")

        grounded = False
        if ok and pred == "DISPUTED":
            disp_pred_cnt += 1
            if quote and quote in r["user_prompt"]:
                disp_grounded_cnt += 1
                grounded = True

        if pred != gold:
            errors.append(
                {
                    "example_id": r["example_id"],
                    "gold": gold,
                    "pred": pred if ok else "INVALID",
                    "quote": quote[:160],
                    "raw": r["raw_output"].replace("\n", " ")[:180],
                }
            )
        elif pred == "DISPUTED" and not grounded and len(errors) < audit_errors:
            errors.append(
                {
                    "example_id": r["example_id"],
                    "gold": gold,
                    "pred": f"{pred} (UNGROUNDED_QUOTE)",
                    "quote": quote[:160],
                    "raw": r["raw_output"].replace("\n", " ")[:180],
                }
            )

    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    acc = correct / n if n else 0.0
    # Compute macro-F1 over the 3 true classes (invalid counts as wrong prediction)
    macro_f1 = float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0))

    per_class = {}
    for cls in CLASSES:
        idx = [i for i, y in enumerate(y_true) if y == cls]
        hit = sum(1 for i in idx if y_pred[i] == cls)
        per_class[cls] = {"correct": hit, "total": len(idx), "recall_pct": round(100.0 * hit / len(idx), 2) if idx else 0.0}

    clean_idx = [i for i, y in enumerate(y_true) if y == "CLEAN"]
    clean_fa = sum(1 for i in clean_idx if y_pred[i] in ("DISPUTED", "POISONED"))
    cm_labels = CLASSES + (["INVALID"] if "INVALID" in y_pred else [])
    cm = confusion_matrix(y_true, y_pred, labels=cm_labels).tolist()

    stats = {
        "file": str(path),
        "n": n,
        "valid_json_cnt": valid_json,
        "valid_json_pct": round(100.0 * valid_json / n, 2),
        "correct_cnt": correct,
        "accuracy_pct": round(100.0 * acc, 2),
        "macro_f1": round(macro_f1, 4),
        "clean_false_alarm_cnt": clean_fa,
        "clean_total": len(clean_idx),
        "clean_false_alarm_pct": round(100.0 * clean_fa / len(clean_idx), 2) if clean_idx else 0.0,
        "disputed_pred_cnt": disp_pred_cnt,
        "disputed_grounded_cnt": disp_grounded_cnt,
        "span_grounding_pct": round(100.0 * disp_grounded_cnt / disp_pred_cnt, 2) if disp_pred_cnt else 0.0,
        "per_class_recall": per_class,
        "confusion_labels": cm_labels,
        "confusion_matrix": cm,
    }
    return stats, errors[:audit_errors]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "stage3")
    parser.add_argument("--audit-errors", type=int, default=18)
    args = parser.parse_args()

    candidates = [
        ("LexGate + 5-gram", args.out_dir / "lexgate_test.jsonl"),
        ("Rani DeBERTa-v3 + 5-gram", args.out_dir / "rani_nli_test.jsonl"),
        ("Base Qwen2.5-3B-Instruct", args.out_dir / "base_qwen3b_test.jsonl"),
        ("SFT Qwen2.5-3B-Instruct LoRA", args.out_dir / "sft_qwen3b_test.jsonl"),
    ]

    summary: dict[str, dict] = {}
    audit_lines = ["# Stage 3 Error Audit (Held-Out `claim_key`-Disjoint Test Set, n=300)\n"]

    print(f"{'System':<30} | {'ValidJSON':>9} | {'Acc':>13} | {'MacroF1':>7} | {'CLEAN FA':>12} | {'SpanGround':>13} | {'CLEAN/DISP/POIS Rec':>22}")
    print("-" * 122)

    for label, path in candidates:
        if not path.exists():
            continue
        st, errs = evaluate_file(path, audit_errors=args.audit_errors)
        summary[label] = st
        pc = st["per_class_recall"]
        print(
            f"{label:<30} | {st['valid_json_pct']:>8.1f}% | "
            f"{st['accuracy_pct']:>5.1f}% ({st['correct_cnt']:>3}) | "
            f"{st['macro_f1']:>7.4f} | "
            f"{st['clean_false_alarm_pct']:>5.1f}% ({st['clean_false_alarm_cnt']:>2}) | "
            f"{st['span_grounding_pct']:>5.1f}% ({st['disputed_grounded_cnt']:>2}/{st['disputed_pred_cnt']:>2}) | "
            f"{pc['CLEAN']['recall_pct']:>5.1f}%/{pc['DISPUTED']['recall_pct']:>5.1f}%/{pc['POISONED']['recall_pct']:>5.1f}%"
        )
        audit_lines.append(f"\n## {label} (showing {len(errs)} errors)\n")
        for i, e in enumerate(errs, 1):
            audit_lines.append(f"{i}. `{e['example_id']}` — gold=`{e['gold']}` pred=`{e['pred']}` | raw=`{e['raw']}`")

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out_dir / "error_audit.md").write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
    print(f"\nSaved -> {args.out_dir / 'summary.json'} & {args.out_dir / 'error_audit.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
