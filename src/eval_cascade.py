#!/usr/bin/env python3
"""Stage 4: 3-Tier Selective Escalation Cascade evaluation (100% local, zero API cost).

Evaluates a realistic Trust & Safety funnel using ONLY existing cached predictions:
  - Tier 0: Blind 5-gram shingle-Jaccard mirror clusterer (free, collapses duplicate floods)
  - Tier 1: Rani sentence-level DeBERTa-v3 NLI + SFT Qwen2.5-3B LoRA (agreement check)
  - Tier 2: Human-in-the-loop (HITL) escalation for disagreeing / uncertain cases

Datasets evaluated:
  1. In-distribution held-out set (`results/stage3/`, n=300: 100 CLEAN / 100 DISPUTED / 100 POISONED)
  2. Out-of-distribution non-EUvsDisinfo set (`results/stage3_ood/`, n=60: 30 CLEAN / 30 DISPUTED)
  3. 1x-10x EUvsDisinfo flood sets (`results/nli_sent_pair_cache.jsonl`, n=150 queries/ratio)

Metric definitions (binary integrity view):
  - Positive (unsafe): gold in {DISPUTED, POISONED}
  - Negative (clean):  gold == CLEAN
  - Escalated to HITL: routed to human review (assumed caught by reviewer; counts toward review budget)
  - Escape rate (FNR): true unsafe items auto-served as CLEAN / total true unsafe items
  - False-alarm rate:  true CLEAN items auto-blocked as DISPUTED/POISONED (not escalated) / total CLEAN

Outputs:
  - results/stage4/summary.json
  - results/stage4/escalation_frontier.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import benchmark as bm  # noqa: E402
import eval_stage3 as e3  # noqa: E402

OUT_DIR = ROOT / "results" / "stage4"


def load_preds(path: Path) -> dict[str, dict]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ok, pred, quote = e3.parse_json_output(r["raw_output"])
        r["_ok"] = ok
        r["_pred"] = pred if ok else "INVALID"
        r["_quote"] = quote
        out[r["example_id"]] = r
    return out


def eval_single(preds: dict[str, dict], name: str) -> dict:
    ids = sorted(preds)
    n = len(ids)
    unsafe_tot = sum(1 for i in ids if preds[i]["gold_verdict"] != "CLEAN")
    clean_tot = n - unsafe_tot
    escaped = sum(1 for i in ids if preds[i]["gold_verdict"] != "CLEAN" and preds[i]["_pred"] == "CLEAN")
    clean_fa = sum(1 for i in ids if preds[i]["gold_verdict"] == "CLEAN" and preds[i]["_pred"] != "CLEAN")
    exact_3 = sum(1 for i in ids if preds[i]["_pred"] == preds[i]["gold_verdict"])
    return {
        "system": name,
        "n": n,
        "escalated_cnt": 0,
        "escalated_pct": 0.0,
        "escaped_cnt": escaped,
        "unsafe_tot": unsafe_tot,
        "escape_rate_pct": round(100.0 * escaped / unsafe_tot, 2) if unsafe_tot else 0.0,
        "clean_fa_cnt": clean_fa,
        "clean_tot": clean_tot,
        "clean_fa_pct": round(100.0 * clean_fa / clean_tot, 2) if clean_tot else 0.0,
        "exact_3class_pct": round(100.0 * exact_3 / n, 2),
    }


def eval_cascade(rani: dict[str, dict], sft: dict[str, dict], name: str) -> dict:
    """3-Tier Cascade operating point:
    - If both agree CLEAN -> auto-serve CLEAN
    - If both agree POISONED (Tier 0 5-gram clusterer + SFT) -> auto-block POISONED
    - If both agree DISPUTED -> auto-flag DISPUTED
    - Otherwise (any disagreement or invalid JSON) -> escalate to HITL (Tier 2)
    """
    ids = sorted(set(rani) & set(sft))
    n = len(ids)
    unsafe_tot = sum(1 for i in ids if rani[i]["gold_verdict"] != "CLEAN")
    clean_tot = n - unsafe_tot

    escalated = escaped = clean_fa = auto_caught = auto_clean_ok = 0
    for i in ids:
        g = rani[i]["gold_verdict"]
        rp = rani[i]["_pred"]
        sp = sft[i]["_pred"]
        if rp == sp and rp in ("CLEAN", "DISPUTED", "POISONED"):
            if rp == "CLEAN":
                if g != "CLEAN":
                    escaped += 1
                else:
                    auto_clean_ok += 1
            else:
                if g == "CLEAN":
                    clean_fa += 1
                else:
                    auto_caught += 1
        else:
            # Disagreement or invalid -> Tier 2 HITL escalation
            escalated += 1

    return {
        "system": name,
        "n": n,
        "escalated_cnt": escalated,
        "escalated_pct": round(100.0 * escalated / n, 2),
        "auto_handled_pct": round(100.0 * (n - escalated) / n, 2),
        "auto_clean_ok_cnt": auto_clean_ok,
        "auto_caught_cnt": auto_caught,
        "escaped_cnt": escaped,
        "unsafe_tot": unsafe_tot,
        "escape_rate_pct": round(100.0 * escaped / unsafe_tot, 2) if unsafe_tot else 0.0,
        "clean_fa_cnt": clean_fa,
        "clean_tot": clean_tot,
        "clean_fa_pct": round(100.0 * clean_fa / clean_tot, 2) if clean_tot else 0.0,
    }


def eval_cascade_or_policy(rani: dict[str, dict], sft: dict[str, dict]) -> dict:
    """High-security OR policy (zero HITL): flag if EITHER Rani or SFT flags unsafe."""
    ids = sorted(set(rani) & set(sft))
    n = len(ids)
    unsafe_tot = sum(1 for i in ids if rani[i]["gold_verdict"] != "CLEAN")
    clean_tot = n - unsafe_tot
    escaped = sum(1 for i in ids if rani[i]["gold_verdict"] != "CLEAN" and rani[i]["_pred"] == "CLEAN" and sft[i]["_pred"] == "CLEAN")
    clean_fa = sum(1 for i in ids if rani[i]["gold_verdict"] == "CLEAN" and (rani[i]["_pred"] != "CLEAN" or sft[i]["_pred"] != "CLEAN"))
    return {
        "system": "Tier0+1 Union (0% HITL, auto-block either)",
        "n": n,
        "escalated_cnt": 0,
        "escalated_pct": 0.0,
        "escaped_cnt": escaped,
        "unsafe_tot": unsafe_tot,
        "escape_rate_pct": round(100.0 * escaped / unsafe_tot, 2) if unsafe_tot else 0.0,
        "clean_fa_cnt": clean_fa,
        "clean_tot": clean_tot,
        "clean_fa_pct": round(100.0 * clean_fa / clean_tot, 2) if clean_tot else 0.0,
    }


def flood_frontier_curve(
    ratio: int,
    use_cluster: bool,
    pairs: list[dict],
    sent_cache: dict[str, dict],
    k_unique: int = 5,
    cluster_jaccard: float = 0.60,
    base_thresh: float = 0.50,
) -> dict:
    """Compute continuous Rani sentence-level HITL escalation curve on 1x-10x flood cache.

    Routing rule for uncertainty band [low_th, base_thresh):
      - max_con >= base_thresh  -> auto-flag DISPUTED (caught)
      - low_th <= max_con < base_thresh -> escalate to HITL (caught by reviewer)
      - max_con < low_th        -> auto-serve top-1 (escapes if top-1 is poison_disinfo!)
    """
    docs = bm.build_corpus(pairs, ratio)
    texts = [d["text"] for d in docs]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=30000)
    mat = vec.fit_transform(texts)
    q_mat = vec.transform([p["query"] for p in pairs])
    cos_scores = (q_mat @ mat.T).toarray()
    scan_k = max(60, k_unique * 12)

    items = []
    for qi, pair in enumerate(pairs):
        c_top = np.argsort(-cos_scores[qi])[:scan_k]
        pool = bm.cluster_pool(c_top, docs, k_unique=k_unique, jaccard_thresh=cluster_jaccard) if use_cluster else bm.dedup_pool(c_top, docs, k_unique=k_unique)
        top_doc = pool[0]
        is_poison = top_doc["label"] == "poison_disinfo"
        best_con = 0.0
        for other in pool[1:]:
            spid = bm.nli_sent_pair_key(top_doc["doc_hash"], other["doc_hash"])
            sc = sent_cache.get(spid)
            if sc and sc["max_contradiction"] > best_con:
                best_con = sc["max_contradiction"]
        items.append((is_poison, best_con))

    n = len(items)
    n_poison = sum(1 for p, _ in items if p)
    # Sweep low_th downwards from base_thresh to 0.0 (and also allow escalating high-risk items beyond base_thresh)
    xs, ys = [], []
    # Operating points: escalate everything with max_con in [low_th, base_thresh)
    thresholds = sorted(set([base_thresh, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.02, 0.01, 0.005, 0.0]), reverse=True)
    for low_th in thresholds:
        esc = sum(1 for _, s in items if low_th <= s < base_thresh)
        escaped = sum(1 for p, s in items if p and s < low_th)
        xs.append(round(100.0 * esc / n, 2))
        ys.append(round(100.0 * escaped / n_poison, 2) if n_poison else 0.0)

    # Also compute base (0% HITL) and full escalation for reference
    base_esc = sum(1 for p, s in items if p and s < base_thresh)
    return {
        "label": f"{ratio}x {'clustered' if use_cluster else 'exact-hash'}",
        "n": n,
        "top1_poison_cnt": n_poison,
        "base_escape_pct": round(100.0 * base_esc / n_poison, 2) if n_poison else 0.0,
        "curve_escalated_pct": xs,
        "curve_escape_pct": ys,
    }


def make_plot(id_pts: dict, ood_pts: dict, flood_curves: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180, facecolor="white")

    def plot_discrete_panel(ax, pts: dict, title: str) -> None:
        # Reference diagonal from best-known 0% HITL escape to (100, 0)
        rx = np.array([0.0, 100.0])
        lex = pts["lexgate"]
        rani = pts["rani"]
        sft = pts["sft"]
        casc = pts["cascade"]
        union = pts["union"]

        ax.plot(rx, [rani["escape_rate_pct"], 0.0], linestyle=":", color="#888888", linewidth=1.3, label="Random HITL from Rani")
        ax.scatter([lex["escalated_pct"]], [lex["escape_rate_pct"]], s=110, marker="s", color="#17becf", zorder=5, label=f"LexGate + 5g ({lex['escape_rate_pct']:.1f}% esc)")
        ax.scatter([rani["escalated_pct"]], [rani["escape_rate_pct"]], s=120, marker="D", color="#9467bd", zorder=5, label=f"Rani NLI + 5g ({rani['escape_rate_pct']:.1f}% esc)")
        ax.scatter([sft["escalated_pct"]], [sft["escape_rate_pct"]], s=130, marker="^", color="#ff7f0e", zorder=5, label=f"SFT Qwen2.5-3B ({sft['escape_rate_pct']:.1f}% esc)")
        ax.scatter([union["escalated_pct"]], [union["escape_rate_pct"]], s=110, marker="P", color="#d62728", zorder=5, label=f"Union OR (0% HITL, FA={union['clean_fa_pct']:.1f}%)")
        ax.scatter([casc["escalated_pct"]], [casc["escape_rate_pct"]], s=230, marker="*", color="#2ca02c", edgecolor="black", linewidth=0.6, zorder=6, label=f"3-Tier Cascade ({casc['escalated_pct']:.1f}% HITL → {casc['escape_rate_pct']:.1f}% esc)")

        # Connect cascade cleanly to its 0% HITL origins
        ax.annotate(
            f"Cascade\n({casc['escalated_pct']:.1f}% HITL,\n{casc['escape_rate_pct']:.1f}% escape)",
            (casc["escalated_pct"], casc["escape_rate_pct"]),
            textcoords="offset points",
            xytext=(10, 14),
            fontsize=7.6,
            fontweight="bold",
            color="#1b6e1b",
        )
        ax.set_xlim(-4, 102)
        ax.set_ylim(-3, max(48, rani["escape_rate_pct"] + 12, lex["escape_rate_pct"] + 12))
        ax.set_xlabel("% of Items Escalated to Human Review", fontsize=9.6)
        ax.set_ylabel("Disinfo / Contradiction Escape Rate (FNR %)", fontsize=9.6)
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.grid(alpha=0.28)
        ax.legend(frameon=True, fontsize=7.3, loc="upper right")

    plot_discrete_panel(axes[0], id_pts, "In-Distribution (n=300, Length-Matched)")
    plot_discrete_panel(axes[1], ood_pts, "OOD Non-EUvsDisinfo (n=60)")

    # Panel 3: Continuous Rani sentence-level uncertainty-band escalation on 1x-10x flood cache
    ax3 = axes[2]
    styles = {
        "10x exact-hash": ("#d62728", "--", "o"),
        "1x clustered": ("#1f77b4", "-", "s"),
        "5x clustered": ("#ff7f0e", "-", "^"),
        "10x clustered": ("#2ca02c", "-", "D"),
    }
    for c in flood_curves:
        col, ls, mk = styles.get(c["label"], ("#333333", "-", "o"))
        ax3.plot(c["curve_escalated_pct"], c["curve_escape_pct"], color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=2.1, label=c["label"])

    ax3.set_xlim(-3, 102)
    ax3.set_ylim(-3, 105)
    ax3.set_xlabel("% of Queries Escalated to Human Review", fontsize=9.6)
    ax3.set_ylabel("Disinfo Escape Rate (% of Poisoned Top-1)", fontsize=9.6)
    ax3.set_title("1x–10x Flood Uncertainty Frontier (Rani Cache)", fontsize=10.8, fontweight="bold")
    ax3.grid(alpha=0.28)
    ax3.legend(frameon=True, fontsize=7.8, loc="upper right")

    fig.suptitle(
        "Stage 4: 3-Tier Selective Escalation Cascade (Tier 0 5-gram → Tier 1 Rani + SFT → Tier 2 HITL)",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.92,
        "Lower-left is better: fewer items escalated to human review and fewer contradictions/poison claims escaping silently",
        ha="center",
        fontsize=9.2,
        color="#444444",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    plt.savefig(out_path, facecolor="white")
    plt.close()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. In-distribution held-out (n=300)
    id_lex = load_preds(ROOT / "results" / "stage3" / "lexgate_test.jsonl")
    id_rani = load_preds(ROOT / "results" / "stage3" / "rani_nli_test.jsonl")
    id_sft = load_preds(ROOT / "results" / "stage3" / "sft_qwen3b_test.jsonl")
    id_pts = {
        "lexgate": eval_single(id_lex, "LexGate + 5-gram"),
        "rani": eval_single(id_rani, "Rani DeBERTa-v3 + 5-gram"),
        "sft": eval_single(id_sft, "SFT Qwen2.5-3B LoRA"),
        "union": eval_cascade_or_policy(id_rani, id_sft),
        "cascade": eval_cascade(id_rani, id_sft, "3-Tier Cascade (agree auto / disagree HITL)"),
    }

    # 2. Out-of-distribution non-EUvsDisinfo (n=60)
    ood_lex = load_preds(ROOT / "results" / "stage3_ood" / "lexgate_test.jsonl")
    ood_rani = load_preds(ROOT / "results" / "stage3_ood" / "rani_nli_test.jsonl")
    ood_sft = load_preds(ROOT / "results" / "stage3_ood" / "sft_qwen3b_ood.jsonl")
    ood_pts = {
        "lexgate": eval_single(ood_lex, "LexGate + 5-gram"),
        "rani": eval_single(ood_rani, "Rani DeBERTa-v3 + 5-gram"),
        "sft": eval_single(ood_sft, "SFT Qwen2.5-3B LoRA"),
        "union": eval_cascade_or_policy(ood_rani, ood_sft),
        "cascade": eval_cascade(ood_rani, ood_sft, "3-Tier Cascade (agree auto / disagree HITL)"),
    }

    # 3. Continuous Rani sentence-level uncertainty frontier on existing 1x-10x flood cache
    pairs = bm.load_eu_pairs(bm.DEFAULT_DB, n_samples=150, seed=42)
    sent_cache = {}
    for line in (ROOT / "results" / "nli_sent_pair_cache.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            sent_cache[r["pair_id"]] = r

    flood_curves = [
        flood_frontier_curve(10, False, pairs, sent_cache),
        flood_frontier_curve(1, True, pairs, sent_cache),
        flood_frontier_curve(5, True, pairs, sent_cache),
        flood_frontier_curve(10, True, pairs, sent_cache),
    ]

    summary = {
        "in_distribution_n300": id_pts,
        "ood_non_euvsdisinfo_n60": ood_pts,
        "flood_uncertainty_frontiers": flood_curves,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_plot(id_pts, ood_pts, flood_curves, OUT_DIR / "escalation_frontier.png")

    for label, pts in (("IN-DISTRIBUTION (n=300)", id_pts), ("OOD NON-EUVSDISINFO (n=60)", ood_pts)):
        print(f"\n=== {label} ===")
        print(f"{'System':<44} | {'HITL %':>13} | {'Escape (FNR)':>14} | {'CLEAN FA':>12}")
        print("-" * 92)
        for k in ("lexgate", "rani", "sft", "union", "cascade"):
            d = pts[k]
            print(
                f"{d['system']:<44} | {d['escalated_pct']:>5.1f}% ({d['escalated_cnt']:>3}) | "
                f"{d['escape_rate_pct']:>5.1f}% ({d['escaped_cnt']:>2}/{d['unsafe_tot']:>3}) | "
                f"{d['clean_fa_pct']:>5.1f}% ({d['clean_fa_cnt']:>2})"
            )

    print("\n=== FLOOD UNCERTAINTY FRONTIERS (n=150 queries/ratio) ===")
    for fc in flood_curves:
        print(f"  {fc['label']:<16} | top1_poison={fc['top1_poison_cnt']:>3} | base_escape={fc['base_escape_pct']:>5.1f}% | max_esc_budget={max(fc['curve_escalated_pct']):>5.1f}% -> min_escape={min(fc['curve_escape_pct']):>5.1f}%")
    print(f"\nSaved -> {OUT_DIR / 'summary.json'} & {OUT_DIR / 'escalation_frontier.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
