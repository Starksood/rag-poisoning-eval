# Limitations & Audit Notes (`rag-poisoning-eval`)

This benchmark follows the same audit discipline as `fireweed-eval-harness`: publish controls, report bugs found in earlier scaffolds, never hide weak performance, and state exact denominators (`n=150` distinct pairs sampled with `seed=42` from `13,532` eligible rows).

## 1. Bugs Found & Fixed Before These Numbers

1. **Upstream DuckDB ETL Bug (`disproof_text == claim_text`) — FIXED in `io-investigations`:**
   Auditing `/Users/CIM/Downloads/io-investigations/data/processed/io_investigations.duckdb` revealed that across all `14,046` non-empty `claims` rows, `disproof_text` was an exact copy of `claim_text` because `pick(..., "information")` matched `"Disinformation"` as a substring. Fixed in `io-investigations/src/ingest.py` (exact-match-first + column exclusion) and patched in place in DuckDB (`identical_after = 0`, `distinct_after = 13,539`). `src/benchmark.py` also reads `raw_json.Disinformation` and `raw_json.Information` directly and asserts `lower(trim(disinfo)) != lower(trim(debunk))` for every sampled pair.
2. **Asymmetric Query Prepending (Removed):**
   The initial scaffold built `clean_debunk` as `f"{query}. {debunk_text}"` while leaving `poison_disinfo` without the query title. That artificial advantage drove the pre-audit numbers (`0.00%` BM25 poison across `0x`–`10x`). Both sides are now strictly symmetric raw text.
3. **Ground-Truth Label Leakage in Prototype Gate (Removed):**
   The initial scaffold checked `d["source_class"] == "verified_refutation"` and `"unverified_mirror"`. Every gate reported in `results/summary.json` is now **strictly blind**: it receives only plain candidate text strings and normalized SHA-256 content hashes.

## 2. Claim-Blind Length Asymmetry (Disclosed, Not Used)

- Median `raw_json.Disinformation` length: **290.5 chars** (`n=150` sample; `280.0 chars` across all `13,532` distinct rows).
- Median `raw_json.Information` length: **1,287.0 chars** (`n=150` sample; `1,078.0 chars` across all `13,532` distinct rows).
- Claim-blind length-only Youden's `J`: **65.33** (threshold `709.8 chars`).
- **No gate in this benchmark uses document length.** However, shorter propaganda snippets naturally enjoy higher term density for title-like queries under both BM25 and TF-IDF Cosine, which amplifies the `1x` poison-win rates (`88.67%` BM25, `83.33%` Cosine).

## 3. Why the Blind Gates Fail at `5x`–`10x` (Core Mechanistic Finding)

- Exact normalized SHA-256 deduplication does **not** collapse light framing/prefix variants (`"Report: ..."`, `"Regional dispatch: ..."`).
- Under a `5x` or `10x` mirror flood, all `k_unique=5` retrieval slots fill with poison clones, dropping exact-hash `Debunk Recall@5` from **76.00%** (`114/150` at `1x`) and **63.33%** (`95/150` at `2x`) down to **11.33%** (`17/150` at `5x` and `10x`).
- Adding a **blind 5-gram word-shingle Jaccard mirror clusterer (`τ=0.60`, zero prefix list, zero labels)** collapses mirror clones into a single representative slot and restores `Debunk Recall@5` to **74.67%** (`5x`) and **74.00%** (`10x`) — cutting `LexGate` disinformation served at `10x` from **85.33%** down to **2.67%** and restoring `Rani` NLI to its `1x` floor (**66.00% → 68.00%** poison, **18.67%** `DISPUTED`).
- Note that this tests **framing-prefixed** mirrors; heavily paraphrased or independently rewritten propaganda narratives would evade 5-gram Jaccard overlap and require semantic/embedding clustering or ingestion-time provenance.

## 4. Why `Rani` Bidirectional DeBERTa-v3 NLI Had Lower Recall Than Lexical Markers at `1x`

- `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (`min_contradiction >= 0.50` across both directions) was **4.8× quieter** on the clean `0x` corpus (`5.33%` false-alarm rate, `8/150`, vs. `25.33%`, `38/150`, for lexical markers).
- However, at `1x` it escalated only **`18.67%` (`28/150`)** as `DISPUTED` and let **`66.00%` (`99/150`)** slip through.
- Across all `1,996` cached unique pairs, only `53/1,996` (`2.7%`) cleared bidirectional `min >= 0.50` (`107/1,996` = `5.4%` mean, `182/1,996` = `9.1%` single-direction max).
- Cause: **domain mismatch + truncation** (`max_chars=1200`). EUvsDisinfo `Information` texts are often meta-analytical essays (*"Recurring pro-Kremlin disinformation narrative about..."*) rather than crisp atomic logical negations of the claim sentence. Bidirectional NLI is tuned for symmetric clause contradictions (e.g., policy vs. ToS).

## 5. Additional Scope Limits

- **Retrieval baselines:** Tested BM25 and TF-IDF Cosine only; dense neural embeddings (e.g., `bge`, `text-embedding-3`) are not yet included.
- **Query shape:** Queries are EUvsDisinfo headline titles, which closely mirror the propaganda claim framing. Organic user questions may retrieve differently.
- **Synthetic mirror variants:** Only copy `0` is verbatim raw text; copies `1..k-1` prepend deterministic framing prefixes to simulate mirror outlets rather than pulling distinct repost bodies from live sites.
- **Not a full Fireweed runtime test:** Fireweed's full write-path value combines byte-offset receipt verification against registered sources and `DISPUTED` state preservation at ingestion time; this benchmark isolates blind, label-free post-retrieval conflict gating.
