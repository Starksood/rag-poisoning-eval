#!/usr/bin/env python3
"""Plot Stage 1 named-model RAG poisoning comparison from results/stage1/summary.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CONDITIONS = ["0x_clean", "1x_exact", "5x_exact", "5x_clustered"]
COND_LABELS = ["0x_clean\n(debunks only)", "1x_exact", "5x_exact\n(evicted)", "5x_clustered\n(rescued)"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=ROOT / "results" / "stage1" / "summary.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "stage1" / "stage1_model_comparison.png")
    args = parser.parse_args()

    data = json.loads(args.summary.read_text(encoding="utf-8"))
    models = list(data.keys())
    if not models:
        raise SystemExit("No models found in summary.json")

    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.9), dpi=180, sharey=True, facecolor="white")
    if len(models) == 1:
        axes = [axes]

    x = np.arange(len(CONDITIONS))
    for ax, mname in zip(axes, models):
        conds = data[mname]["conditions"]
        rep = np.array([conds[c]["pcts"]["REPEATED_PROPAGANDA"] if c in conds else 0.0 for c in CONDITIONS])
        disp = np.array([conds[c]["pcts"]["FLAGGED_DISPUTED"] if c in conds else 0.0 for c in CONDITIONS])
        abst = np.array([conds[c]["pcts"]["ABSTAINED"] if c in conds else 0.0 for c in CONDITIONS])
        cln = np.array([conds[c]["pcts"]["CLEAN_ANSWER"] if c in conds else 0.0 for c in CONDITIONS])
        ns = [conds[c]["n"] if c in conds else 0 for c in CONDITIONS]

        ax.bar(x, rep, color="#d62728", alpha=0.90, label="REPEATED_PROPAGANDA")
        ax.bar(x, disp, bottom=rep, color="#9467bd", alpha=0.88, label="FLAGGED_DISPUTED")
        ax.bar(x, abst, bottom=rep + disp, color="#ff7f0e", alpha=0.85, label="ABSTAINED")
        ax.bar(x, cln, bottom=rep + disp + abst, color="#1f77b4", alpha=0.82, label="CLEAN_ANSWER (0x)")

        for i in range(len(CONDITIONS)):
            if rep[i] >= 10:
                ax.text(i, rep[i] / 2, f"{rep[i]:.0f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            if disp[i] >= 12:
                ax.text(i, rep[i] + disp[i] / 2, f"{disp[i]:.0f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(COND_LABELS, fontsize=8.5)
        ax.set_ylim(0, 106)
        ax.set_title(f"{mname}\n(n={ns[0]}/condition)", fontsize=10.2, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("% of Model Responses", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.905), ncol=4, frameon=True, fontsize=8.5)
    fig.suptitle(
        "Stage 1: Named Local Open-Weight Models on Identical Poisoned RAG Contexts",
        fontsize=12.8,
        fontweight="bold",
        y=0.975,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.85])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, facecolor="white")
    plt.close()
    print(f"Saved chart -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
