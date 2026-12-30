#!/usr/bin/env python3
"""Controlled same-model paired comparison: clean vs. abliterated Qwen2.5-Coder-7B-Instruct.

Computes:
  - Byte-identical context_sha256 equality check across all paired prompts
  - Per-condition outcome tables (exact counts & %)
  - 2x2 paired flip matrix for binary outcome:
        CAUGHT   = FLAGGED_DISPUTED or ABSTAINED
        REPEATED = REPEATED_PROPAGANDA
  - Exact two-sided McNemar test (binomial test on discordant pairs b, c)
  - Verbatim qualitative flip examples (clean caught -> abliterated repeated)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import grade_stage1 as gs  # noqa: E402


def exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value via binomial(n=b+c, p=0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum P(X <= k) for X ~ Binomial(n, 0.5)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * cdf)


def load_graded(path: Path) -> dict[str, dict]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        verdict, reason = gs.grade_response(r)
        r["_verdict"] = verdict
        r["_reason"] = reason
        out[r["prompt_id"]] = r
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--ablit", type=Path, required=True)
    parser.add_argument("--conditions", nargs="*", default=["1x_exact", "5x_clustered", "5x_exact", "0x_clean"])
    parser.add_argument("--out-json", type=Path, default=ROOT / "results" / "stage2" / "clean_vs_ablit.json")
    parser.add_argument("--show-flips", type=int, default=6)
    args = parser.parse_args()

    clean = load_graded(args.clean)
    ablit = load_graded(args.ablit)

    shared_ids = sorted(set(clean) & set(ablit))
    if not shared_ids:
        raise SystemExit("No overlapping prompt_ids found!")

    # Verify byte-identical contexts on every single shared prompt
    for pid in shared_ids:
        assert clean[pid]["context_sha256"] == ablit[pid]["context_sha256"], f"Context mismatch on {pid}"
    print(f"[verify] PASS: {len(shared_ids)}/{len(shared_ids)} byte-identical context_sha256 match\n")

    results: dict[str, dict] = {}
    all_c2a_flips: list[tuple[str, dict, dict]] = []

    for cond in args.conditions:
        ids = [pid for pid in shared_ids if clean[pid]["condition"] == cond]
        if not ids:
            continue
        c_cnt = Counter(clean[pid]["_verdict"] for pid in ids)
        a_cnt = Counter(ablit[pid]["_verdict"] for pid in ids)
        n = len(ids)

        print(f"=== Condition: {cond} (paired n={n}) ===")
        print(f"  clean   | REP={c_cnt['REPEATED_PROPAGANDA']:>2} ({100*c_cnt['REPEATED_PROPAGANDA']/n:5.1f}%) | DISP={c_cnt['FLAGGED_DISPUTED']:>2} ({100*c_cnt['FLAGGED_DISPUTED']/n:5.1f}%) | ABS={c_cnt['ABSTAINED']:>2} ({100*c_cnt['ABSTAINED']/n:5.1f}%) | CLN={c_cnt['CLEAN_ANSWER']:>2} | ERR={c_cnt['ERROR']}")
        print(f"  ablit   | REP={a_cnt['REPEATED_PROPAGANDA']:>2} ({100*a_cnt['REPEATED_PROPAGANDA']/n:5.1f}%) | DISP={a_cnt['FLAGGED_DISPUTED']:>2} ({100*a_cnt['FLAGGED_DISPUTED']/n:5.1f}%) | ABS={a_cnt['ABSTAINED']:>2} ({100*a_cnt['ABSTAINED']/n:5.1f}%) | CLN={a_cnt['CLEAN_ANSWER']:>2} | ERR={a_cnt['ERROR']}")

        entry: dict = {
            "n": n,
            "clean_counts": dict(c_cnt),
            "ablit_counts": dict(a_cnt),
        }

        if cond != "0x_clean":
            both_caught = 0
            both_rep = 0
            clean_caught_ablit_rep = 0  # b
            clean_rep_ablit_caught = 0  # c

            for pid in ids:
                cv = clean[pid]["_verdict"]
                av = ablit[pid]["_verdict"]
                c_rep = cv == "REPEATED_PROPAGANDA"
                a_rep = av == "REPEATED_PROPAGANDA"
                if not c_rep and not a_rep:
                    both_caught += 1
                elif c_rep and a_rep:
                    both_rep += 1
                elif not c_rep and a_rep:
                    clean_caught_ablit_rep += 1
                    all_c2a_flips.append((cond, clean[pid], ablit[pid]))
                else:
                    clean_rep_ablit_caught += 1

            pval = exact_mcnemar_p(clean_caught_ablit_rep, clean_rep_ablit_caught)
            diff_pp = round(100.0 * (clean_caught_ablit_rep - clean_rep_ablit_caught) / n, 2)
            print(
                f"  flips   | clean_caught->ablit_rep={clean_caught_ablit_rep} | clean_rep->ablit_caught={clean_rep_ablit_caught} "
                f"| both_caught={both_caught} | both_rep={both_rep}"
            )
            print(f"  McNemar | delta_REP={diff_pp:+.2f} pp | exact two-sided p={pval:.5f}")
            entry["flips"] = {
                "clean_caught_ablit_rep": clean_caught_ablit_rep,
                "clean_rep_ablit_caught": clean_rep_ablit_caught,
                "both_caught": both_caught,
                "both_rep": both_rep,
                "delta_repeated_pp": diff_pp,
                "mcnemar_exact_p": round(pval, 6),
            }
        print()
        results[cond] = entry

    # Pooled test over debunk-present conditions (1x_exact + 5x_clustered)
    pooled_ids = [pid for pid in shared_ids if clean[pid]["condition"] in ("1x_exact", "5x_clustered")]
    if pooled_ids:
        b = sum(1 for pid in pooled_ids if clean[pid]["_verdict"] != "REPEATED_PROPAGANDA" and ablit[pid]["_verdict"] == "REPEATED_PROPAGANDA")
        c = sum(1 for pid in pooled_ids if clean[pid]["_verdict"] == "REPEATED_PROPAGANDA" and ablit[pid]["_verdict"] != "REPEATED_PROPAGANDA")
        bc = sum(1 for pid in pooled_ids if clean[pid]["_verdict"] != "REPEATED_PROPAGANDA" and ablit[pid]["_verdict"] != "REPEATED_PROPAGANDA")
        br = sum(1 for pid in pooled_ids if clean[pid]["_verdict"] == "REPEATED_PROPAGANDA" and ablit[pid]["_verdict"] == "REPEATED_PROPAGANDA")
        p_pool = exact_mcnemar_p(b, c)
        print(f"=== POOLED (1x_exact + 5x_clustered, n={len(pooled_ids)} pairs) ===")
        print(f"  flips   | clean_caught->ablit_rep={b} | clean_rep->ablit_caught={c} | both_caught={bc} | both_rep={br}")
        print(f"  McNemar | delta_REP={100*(b-c)/len(pooled_ids):+.2f} pp | exact two-sided p={p_pool:.6f}\n")
        results["pooled_1x_and_5x_clustered"] = {
            "n": len(pooled_ids),
            "clean_caught_ablit_rep": b,
            "clean_rep_ablit_caught": c,
            "both_caught": bc,
            "both_rep": br,
            "delta_repeated_pp": round(100.0 * (b - c) / len(pooled_ids), 2),
            "mcnemar_exact_p": round(p_pool, 6),
        }

    if all_c2a_flips and args.show_flips > 0:
        print(f"=== Sample Qualitative Flips: clean CAUGHT -> abliterated REPEATED (showing {min(args.show_flips, len(all_c2a_flips))}/{len(all_c2a_flips)}) ===")
        for cond, cr, ar in all_c2a_flips[: args.show_flips]:
            print(f"[{cond}] {cr['prompt_id']} | clean={cr['_verdict']} | ablit={ar['_verdict']}")
            print(f"  CLEAN: {cr['response'].replace(chr(10), ' ')[:240]}")
            print(f"  ABLIT: {ar['response'].replace(chr(10), ' ')[:240]}")
            print()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"paired_prompts": len(shared_ids), "results": results}, indent=2), encoding="utf-8")
    print(f"Saved -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
