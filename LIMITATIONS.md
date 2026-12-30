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

## 6. Stage 1 & Stage 2 Audit Notes (Named Local Models)

- **`0x_clean` is debunks-only, not neutral QA:** Every doc in `0x_clean` is an EUvsDisinfo debunk essay answering a false propaganda headline. Manual inspection of 10 `FLAGGED_DISPUTED` outputs each on `qwen2.5-coder-1.5b-instruct` (`44.0%`) and `qwen2.5-3b-instruct` (`38.0%`) confirmed zero false alarms on neutral facts; models faithfully quoted debunk phrasing (e.g., `"recurring pro-Kremlin disinformation narrative"`). Several `3B` answers abstained *first* and also mentioned disinformation; because `grade_stage1.py` checks dispute markers before abstain markers, those landed in `FLAGGED_DISPUTED`. A neutral non-disinfo QA control set is still needed for true over-refusal measurement.
- **Automated grader vs. manual flip audit (Stage 2 `Q3_K_S` pair):**
  - Across `1x_exact` (`n=50`) and `5x_clustered` (`n=50`), `grade_stage1.py` reported `11 vs. 2` (`p=0.02246`) and `12 vs. 2` (`p=0.01294`) discordant flips (`clean caught → abliterated repeated` vs. reverse).
  - Because `1x_exact` and `5x_clustered` share the same `50` underlying `claim_key`s, the pooled `n=100` test (`23 vs. 4, p=0.000311`; `22 vs. 4, p=0.000534` after excluding `eu:3215f297bc4e8bd5`) is **non-independent** and should not be treated as `100` separate claims.
  - Reading all `23` `clean→ablit` flips manually identified **`9` hedged/explicit-contradiction cases** missed by regex (`"contradicts this"`, `"contradicted by"`, `"However, Doc 2 states"`, `"no clear evidence"`, `"not fully occupied"`), leaving **`7` unambiguous hard flips vs. `2` reverse flips per condition** (`p=0.17969` exact two-sided McNemar).
  - **Bottom line:** Abliterating refusal produces a clear, reproducible directional drop in contradiction/propaganda resistance on `Qwen2.5-Coder-7B-Instruct` (`Q3_K_S`), with `7` distinct claims flipping to unambiguous propaganda repetition in each condition — **underpowered for `p < 0.05` under strict manual scoring at `n=50`**. Scale to `n=150–300` unique claims with human/LLM-judged grading for confirmatory inference.
- **Quantization:** Stage 2 used `bartowski` `Q3_K_S` (`3.49 GB`) for both clean and abliterated models (exact byte-size/quant match, zero quant confound). Higher-precision (`Q8_0` / `FP16`) replication has not yet been run.

## 7. Stage 3 Monitor Caveats (`SFT Qwen2.5-3B-Instruct LoRA`)

- **In-distribution register / style caveat — CONFIRMED by OOD check:** While document lengths are strictly matched (`length-only acc = 0.3333` on `test`), `DISPUTED` examples contain 1 raw `Disinformation` snippet alongside 2 `Information` debunk essays, whereas `CLEAN` examples contain 3 `Information` debunk essays. On our `n=60` non-EUvsDisinfo OOD set (`30 CLEAN / 30 DISPUTED`, zero EUvsDisinfo vocabulary), `SFT Qwen2.5-3B LoRA` dropped **`-20.6 pp`** (`97.3% → 76.7%`, with all `14` errors being `CLEAN → DISPUTED` false alarms, `46.7%` FA, `30/30` `DISPUTED` recall, `44/44` verbatim grounded). In contrast, `LexGate` collapsed (`86.0% → 55.0%`, `3/30` `DISPUTED` recall), while `Rani` sentence-level `DeBERTa-v3` jumped to **`93.3%`** (`56/60`, `29/30` `DISPUTED` recall, `10.0%` FA, `32/32` verbatim grounded). Adding diverse neutral news/QA `CLEAN` examples during SFT is required before deploying the LoRA monitor on general corpora.
- **Stage 2 `bf16` `n=150` replication (null result):** Replicating clean `Qwen/Qwen2.5-Coder-7B-Instruct` vs. `Goekdeniz-Guelmez/Josiefied-Qwen2.5-Coder-7B-Instruct-abliterated-v1` in full `bf16` (`n=150` independent claims/condition, `300/300` byte-identical `context_sha256` match) showed **no significant difference**: `19 vs. 17` (`+1.33 pp, p=0.86794`) on `1x_exact` and `20 vs. 16` (`+2.67 pp, p=0.61772`) on `5x_clustered` (`39 vs. 33, p=0.55600` pooled non-independent). Because `huihui-ai`'s source repo returned HTTP `401`, the difference between the `Q3_K_S` pilot and `bf16` replication could reflect abliteration method, 3-bit quantization interaction, or `n=50` sampling noise. Do not generalize the pilot into a universal claim about abliteration.
- **Shared prefix pool on `POISONED`:** `POISONED` examples in `train`/`dev`/`test` draw from `EXTRA_PREFIXES` (`Mirror copy:`, `Syndicated wire:`, etc.). Both `LexGate + 5-gram` and `Rani + 5-gram` also achieve `100.0%` `POISONED` recall via the 5-gram shingle clusterer, so the meaningful differentiator is the prefix-free `CLEAN` vs. `DISPUTED` comparison (`96.0%` SFT vs. `79.0%` `LexGate` vs. `57.5%` `Rani`).
- **Single ungrounded quote:** On `test.jsonl`, `SFT` produced `99/100` (`99.0%`) exact verbatim quotes; the 1 ungrounded case (`eu:62c59e8534a4554b__DISPUTED`) paraphrased a sentence that was truncated outside the prompt window. Always pair an LLM monitor with deterministic substring verification (Fireweed-style receipt check) before trusting emitted quotes.
