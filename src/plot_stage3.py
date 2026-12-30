#!/usr/bin/env python3
"""Plot Stage 3 RAG Integrity Monitor head-to-head comparison (n=300 held-out test)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    summ = json.loads((ROOT / "results" / "stage3" / "summary.json").read_text(encoding="utf-8"))
    labels = list(summ.keys())
    short = [
        "Base\nQwen2.5-3B",
        "Rani NLI\n+ 5-gram",
        "LexGate\n+ 5-gram",
        "SFT LoRA\nQwen2.5-3B",
    ]
    order = [
        "Base Qwen2.5-3B-Instruct",
        "Rani DeBERTa-v3 + 5-gram",
        "LexGate + 5-gram",
        "SFT Qwen2.5-3B-Instruct LoRA",
    ]
    ordered = [k for k in order if k in summ]
    x = np.arange(len(ordered))

    acc = [summ[k]["accuracy_pct"] for k in ordered]
    fa = [summ[k]["clean_false_alarm_pct"] for k in ordered]
    sg = [summ[k]["span_grounding_pct"] for k in ordered]
    c_rec = [summ[k]["per_class_recall"]["CLEAN"]["recall_pct"] for k in ordered]
    d_rec = [summ[k]["per_class_recall"]["DISPUTED"]["recall_pct"] for k in ordered]
    p_rec = [summ[k]["per_class_recall"]["POISONED"]["recall_pct"] for k in ordered]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=180, facecolor="white")

    # Panel 1: Overall Accuracy vs CLEAN False Alarm Rate
    w = 0.26
    b1 = ax1.bar(x - w, acc, width=w, color="#2ca02c", alpha=0.90, label="3-Class Accuracy (%)")
    b2 = ax1.bar(x, fa, width=w, color="#d62728", alpha=0.88, label="CLEAN False-Alarm Rate (%) ↓")
    b3 = ax1.bar(x + w, sg, width=w, color="#1f77b4", alpha=0.85, label="Verbatim Quote Grounding (%)")
    ax1.axhline(33.33, color="#555555", linestyle="--", linewidth=1.2, label="Chance / Length-Only (33.3%)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(short[: len(ordered)], fontsize=8.8)
    ax1.set_ylim(0, 126)
    ax1.set_ylabel("Percentage (%)", fontsize=10)
    ax1.set_title("Overall Performance & False Alarms (n=300)", fontsize=11.2, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(frameon=True, fontsize=7.6, loc="upper center", ncol=2)

    # Panel 2: Per-class recall breakdown
    r1 = ax2.bar(x - w, c_rec, width=w, color="#1f77b4", alpha=0.88, label="CLEAN Recall")
    r2 = ax2.bar(x, d_rec, width=w, color="#9467bd", alpha=0.88, label="DISPUTED Recall")
    r3 = ax2.bar(x + w, p_rec, width=w, color="#ff7f0e", alpha=0.88, label="POISONED Recall")

    for bars in (r1, r2, r3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(short[: len(ordered)], fontsize=8.8)
    ax2.set_ylim(0, 126)
    ax2.set_ylabel("Recall (%)", fontsize=10)
    ax2.set_title("Per-Class Recall (100 CLEAN / 100 DISPUTED / 100 POISONED)", fontsize=11.2, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(frameon=True, fontsize=7.8, loc="upper center", ncol=3)

    fig.suptitle(
        "Stage 3: Length-Controlled, claim_key-Disjoint RAG Integrity Monitor Eval (n=300)",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.92,
        "Zero overlap with Stage 1/2 & train/dev · Length-only LogisticRegression baseline = 33.33% (exact chance)",
        ha="center",
        fontsize=9.2,
        color="#444444",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    out = ROOT / "results" / "stage3" / "stage3_monitor_comparison.png"
    plt.savefig(out, facecolor="white")
    plt.close()
    print(f"Saved -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
