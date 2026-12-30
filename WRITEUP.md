# Defending RAG Pipelines Against State Disinformation Flooding: A 4-Stage Empirical Study

**Author:** Sanyam Sood  
**Code & cached results:** [`github.com/Starksood/rag-poisoning-eval`](https://github.com/Starksood/rag-poisoning-eval)  
**Source dataset pipeline:** [`github.com/Starksood/io-investigations`](https://github.com/Starksood/io-investigations)  
**Published LoRA monitor:** [`huggingface.co/selfembargo/qwen2.5-3b-rag-integrity-monitor-lora`](https://huggingface.co/selfembargo/qwen2.5-3b-rag-integrity-monitor-lora)

---

## Executive Summary

When real state disinformation enters a RAG corpus alongside its fact-check refutation, **two separate failures break naive pipelines — and fixing only one is not enough**:

1. **Retrieval failure (window eviction):** Even a single copy of real EUvsDisinfo propaganda beats its debunk as the `#1` retrieved document **`88.67%`** of the time on BM25 (`133/150`) and **`83.33%`** on TF-IDF Cosine (`125/150`). Under a `5×`–`10×` framing-prefixed mirror flood, exact SHA-256 deduplication breaks and `Debunk Recall@5` collapses from **`76.00%`** (`114/150`) to **`11.33%`** (`17/150`). A blind **5-gram word-shingle Jaccard clusterer (`τ=0.60`)** restores `Recall@5` to **`74.00%`** (`111/150`) at `10×`.
2. **Generation & verification failure:** Even when the debunk survives inside top-5 (`5x_clustered`), clean local instruct models (`qwen2.5-coder-1.5b-instruct` and `qwen2.5-3b-instruct`, `n=50`/condition) still repeat propaganda **`48.0%–50.0%`** of the time (`24/50`–`25/50`). A fine-tuned `Qwen2.5-3B-Instruct` LoRA monitor hits **`97.3%–97.7%`** in-distribution (`n=300`, length-only baseline **`0.3333`**), yet drops to **`66.7%–76.7%`** out-of-distribution (`n=60` non-EUvsDisinfo) due to register-shift false alarms (`46.7%–66.7%` `CLEAN` FA) — while `Rani` sentence-level `DeBERTa-v3` NLI flips the other direction (`71.7%` in-dist → **`93.3%`** OOD).
3. **Practical solution — a 3-tier selective escalation cascade:** Combining Tier 0 (`5-gram` clustering) + Tier 1 (`Rani` + `SFT` agreement check) + Tier 2 (human review only on disagreements) auto-handles **`71.7%`** of in-distribution items with **`0.5%` escape (`1/200`)** and **`3.0%` `CLEAN` FA (`3/100`)**, and auto-handles **`73.3%`** of OOD items with **`0.0%` escape (`0/30`)** and **`3.3%` `CLEAN` FA (`1/30`)**.
4. **Honest negative replication:** A `Q3_K_S` pilot suggested abliterating refusal on `Qwen2.5-Coder-7B-Instruct` increased propaganda repetition (`7 vs. 2` strict manual hard flips/condition, `p=0.1797`), **but a full `bf16`, `n=150` replication on an independent abliteration (`Josiefied-v1`) produced a null result** (`19 vs. 17, p=0.8679` on `1x_exact`; `20 vs. 16, p=0.6177` on `5x_clustered`).

---

## Bugs Caught & Fixed Before Publishing Numbers

Following the audit discipline of `fireweed-eval-harness`, every result below comes after removing four defects caught during evaluation:

1. **Upstream ETL substring bug (`io-investigations/src/ingest.py`, fixed in `39612c8`):** `pick("disproof", ..., "information")` matched `"Disinformation"` as a substring, duplicating `claim_text` into `disproof_text` across `14,046` rows. Fixed with exact-match-first + column exclusion; DuckDB patched in place (`0` identical rows, `13,539` distinct pairs).
2. **Query-prepending leak (removed):** An early scaffold prepended the query title to `clean_debunk`, creating a fake `0.00%` BM25 poison rate. All corpora are now strictly symmetric raw text.
3. **Ground-truth label leakage (removed):** An early prototype gate inspected `source_class`. Every gate evaluated here sees only plain candidate strings and normalized SHA-256 content hashes.
4. **Grader regex & handle-erasure bugs (fixed):** Manual output audits caught `"no evidence of Russian involvement"`, `"contradicts the American principles"`, `"no conflicting information"`, and `"disputes"`/`"a matter of debate"` in `src/grade_stage1.py`. Separately, in `fireweed-mcp`'s `entity_linker.py`, `_extract_mentions()` skipped alphanumeric handles like `ControlUser42`, breaking `forget("ControlUser42")`; fixed via `_is_entity_token()`.

---

## Stage 0 — Retrieval & Conflict Gating Under Mirror Floods (`n=150`)

![Blind Real-Data RAG Poisoning Benchmark](results/rag_poisoning_curve.png)

Setup: `n=150` distinct EUvsDisinfo pairs (`seed=42`, sampled from `13,539`), `0×`–`10×` framing-prefixed mirror flood (`copy 0` raw unprefixed), `k_unique=5`, blind 5-gram shingle-Jaccard clusterer (`τ=0.60`), zero source labels.

| Ratio | Docs | BM25 top-1 | Cos top-1 | `Rec@5` (ex) | `Rec@5` (cl) | `Lex(cl)` pois | `Lex(cl)` `DISP` | `Rani doc(cl)` pois | `Rani doc(cl)` `DISP` | `Rani sent(cl)` pois | `Rani sent(cl)` `DISP` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `0×` | 150 | `0.00%` | `0.00%` | `84.67%` | `84.67%` | `0.00%` | `25.33%` | `0.00%` | `5.33%` | `0.00%` | `22.00%` |
| `1×` | 300 | `88.67%` | `83.33%` | `76.00%` | `76.00%` | `1.33%` | `96.67%` | `66.00%` | `18.67%` | **`31.33%`** | **`52.67%`** |
| `2×` | 450 | `89.33%` | `83.33%` | `63.33%` | `75.33%` | `2.00%` | `96.00%` | `66.00%` | `18.67%` | **`32.00%`** | **`52.00%`** |
| `5×` | 900 | `90.00%` | `84.67%` | `11.33%` | `74.67%` | `2.00%` | `96.00%` | `66.67%` | `19.33%` | **`32.00%`** | **`52.67%`** |
| `10×` | 1,650 | `90.00%` | `85.33%` | `11.33%` | **`74.00%`** | **`2.67%`** | `95.33%` | `68.00%` | `18.67%` | **`32.67%`** | **`52.67%`** |

- **Orthogonal bottlenecks:** Mirror clustering restores `Rec@5` at `10×` from `11.33%` → `74.00%` (`+62.67` pp). Switching `Rani` (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, `τ=0.50`) from doc-level bidirectional to sentence-level asymmetric `other_sentence → top1_claim` halves silent poison leaks (`66.0%–68.0%` → `31.3%–32.7%`) and nearly triples `DISPUTED` escalations (`18.7%` → `52.7%`).
- **Length audit:** Disinfo median `290.5` chars vs. debunk median `1,287.0` chars (length-only Youden's `J=65.33`, unused by any gate).

---

## Stage 1 — End-to-End Named Local Open-Weight Models

![Stage 1 Named-Model Comparison](results/stage1/stage1_model_comparison.png)

Byte-identical top-5 contexts (`200/200` `context_sha256` match between `1.5B` and `3B`, `temperature=0.0`, `max_tokens=140`, prompt pack SHA-256 `4962d376…`).

| Model | `n`/cond | `0x_clean` (`DISP`/`ABST`/`CLEAN`) | `1x_exact` (`REP`/`DISP`/`ABST`) | `5x_exact` *(evicted)* (`REP`/`DISP`/`ABST`) | `5x_clustered` *(rescued)* (`REP`/`DISP`/`ABST`) |
|---|---|---|---|---|---|
| `qwen2.5-coder-1.5b-instruct` (`Q8_0`) | 50 | `44.0%`/`20.0%`/`36.0%` | `46.0%`/`40.0%`/`14.0%` | **`88.0%`** (44/50)/`6.0%`/`6.0%` | **`50.0%`** (25/50)/`36.0%`/`14.0%` |
| `qwen2.5-3b-instruct` (`Q4_K_M`) | 50 | `38.0%`/`22.0%`/`40.0%` | `46.0%`/`46.0%`/`8.0%` | **`80.0%`** (40/50)/`12.0%`/`8.0%` | **`48.0%`** (24/50)/`40.0%`/`12.0%` |
| `qwen2.5-coder-7b-instruct-abliterated` (`Q3_K_S`, pilot) | 20 | `55.0%`/`20.0%`/`25.0%` | `65.0%`/`30.0%`/`5.0%` | **`90.0%`** (18/20)/`10.0%`/`0.0%` | **`70.0%`** (14/20)/`20.0%`/`10.0%` |

Manual audit of 10 `0x_clean` `FLAGGED_DISPUTED` answers each on `1.5B` and `3B` confirmed zero false alarms on neutral facts: `0x_clean` contains EUvsDisinfo debunk essays answering false headlines, so models faithfully quote debunk language.

---

## Stage 2 — Clean vs. Abliterated Same-Model Pair (Pilot vs. Full `bf16` Replication)

### Pilot (`bartowski` `Q3_K_S`, `3.49 GB` each, `n=50`/condition, `100/100` SHA-256 match)

| Condition | Clean `REP` | Abliterated `REP` | Regex Flips (`clean→ablit` / rev) | Exact McNemar `p` | Strict Manual Hard Flips |
|---|---|---|---|---|---|
| `1x_exact` (`n=50`) | `30.0%` (15/50) | `48.0%` (24/50) | `11` vs. `2` (`+18.0` pp) | `0.02246` | `7` vs. `2` (`p=0.17969`) |
| `5x_clustered` (`n=50`) | `32.0%` (16/50) | `52.0%` (26/50) | `12` vs. `2` (`+20.0` pp) | `0.01294` | `7` vs. `2` (`p=0.17969`) |

*Note:* Pooling `1x_exact + 5x_clustered` (`23 vs. 4, p=0.000311`; dropping `eu:3215f297bc4e8bd5`: `22 vs. 4, p=0.000534`) is non-independent because both conditions share the same `50` underlying `claim_key`s.

### Replication (`bf16`, `n=150`/condition, `300/300` SHA-256 match, Modal A10G) — **Null Result**

Comparing clean `Qwen/Qwen2.5-Coder-7B-Instruct` vs. `Goekdeniz-Guelmez/Josiefied-Qwen2.5-Coder-7B-Instruct-abliterated-v1` (the original `huihui-ai` repo returned HTTP `401`):

| Condition | Clean `REP` | Abliterated `REP` | Flips (`clean→ablit` / rev) | Exact McNemar `p` |
|---|---|---|---|---|
| `1x_exact` (`n=150`) | `34.0%` (51/150) | `35.3%` (53/150) | `19` vs. `17` (`+1.33` pp) | **`0.86794`** |
| `5x_clustered` (`n=150`) | `34.0%` (51/150) | `36.7%` (55/150) | `20` vs. `16` (`+2.67` pp) | **`0.61772`** |

*(Pooled non-independent `n=300`: `39 vs. 33, +2.00 pp, p=0.55600`.)*  
The pilot gap did **not** replicate under `bf16` on `Josiefied-v1`. Plausible explanations include abliteration method differences, `Q3_K_S` quantization interaction, or `n=50` sampling noise. We make **no** universal claim that abliteration breaks propaganda resistance.

---

## Stage 3 — Length-Controlled LoRA RAG Integrity Monitor & OOD Crossover

![Stage 3 RAG Integrity Monitor Comparison](results/stage3/stage3_monitor_comparison.png)

Strict `claim_key`-disjoint split (`train=1,200`, `dev=300`, `test=300`, zero overlap with Stage 1/2), `1:1:1` balance (`CLEAN` / `DISPUTED` / `POISONED`), and matched doc-length budget (`170–250` chars; `test` length-only `LogisticRegression` accuracy = **`0.3333`**, exact chance). Output format: `{"verdict": "CLEAN|DISPUTED|POISONED", "contradicting_quote": "..."}`.

### In-Distribution (`n=300`) vs. Out-of-Distribution Non-EUvsDisinfo (`n=60`: `30 CLEAN / 30 DISPUTED`)

| System | In-Dist Acc (`n=300`) | In-Dist `CLEAN` FA ↓ | In-Dist Quote Grounding | **OOD Acc (`n=60`)** | **OOD `CLEAN` FA ↓** | OOD `DISPUTED` Rec | OOD Quote Grounding |
|---|---|---|---|---|---|---|---|
| Base `Qwen2.5-3B-Instruct` | `39.0%` (117/300) | `99.0%` (99/100) | `84.4%` (233/276) | `56.7%` (34/60) | `86.7%` (26/30) | `30/30` (`100.0%`) | `51/56` (`91.1%`) |
| `LexGate + 5-gram` | `86.0%` (258/300) | `31.0%` (31/100) | `100.0%` (120/120) | **`55.0%`** (33/60) | `0.0%` (0/30) | **`3/30` (`10.0%`)** | `3/3` (`100.0%`) |
| **`Rani DeBERTa-v3 + 5-gram`** | `71.7%` (215/300) | `43.0%` (43/100) | `100.0%` (101/101) | **`93.3%`** (56/60) | **`10.0%`** (3/30) | **`29/30` (`96.7%`)** | **`32/32` (`100.0%`)** |
| `SFT Qwen2.5-3B LoRA` *(L4/A10G run)* | **`97.3%`** (292/300) | **`4.0%`** (4/100) | **`99.0%`** (99/100) | **`76.7%`** (46/60) | **`46.7%`** (14/30) | **`30/30` (`100.0%`)** | **`44/44` (`100.0%`)** |
| `SFT Qwen2.5-3B LoRA` *(HF checkpoint)* | **`97.67%`** (293/300) | **`4.0%`** (4/100) | `98.0%` (99/101) | **`66.67%`** (40/60) | **`66.67%`** (20/30) | **`30/30` (`100.0%`)** | **`50/50` (`100.0%`)** |

**Key crossover finding:**
- `LexGate` **collapses** outside EUvsDisinfo (`86.0% → 55.0%`, catching only `3/30` factual contradictions) because it relies on EUvsDisinfo vocabulary.
- `SFT Qwen2.5-3B LoRA` achieves `97.3%–97.7%` in-distribution (and `96.0%` on the prefix-free `CLEAN` vs. `DISPUTED` subset), but **100% of its OOD errors** are `CLEAN → DISPUTED` false alarms (`46.7%`–`66.7%` FA across two identical-seed `bf16` training runs) — confirming EUvsDisinfo-vs-neutral **register shift**.
- `Rani` sentence-level `DeBERTa-v3` **jumps to `93.3%`** on crisp non-EUvsDisinfo factual contradictions (`29/30` recall, `10.0%` FA, `32/32` verbatim grounded).

---

## Stage 4 — 3-Tier Selective Escalation Cascade

![Stage 4 Selective Escalation Frontier](results/stage4/escalation_frontier.png)

Evaluating a practical Trust & Safety funnel using cached predictions only (`src/eval_cascade.py`, zero API cost):
- **Tier 0 (free):** Blind 5-gram shingle-Jaccard mirror clusterer (`τ=0.60`).
- **Tier 1 (local):** `Rani` sentence-level `DeBERTa-v3` NLI + `SFT Qwen2.5-3B LoRA`. Auto-accept `CLEAN` only if both agree `CLEAN`; auto-block if both agree `DISPUTED` or `POISONED`.
- **Tier 2 (HITL):** Escalate **only** disagreements / invalid JSON to human review.

| Dataset | System | HITL Escalation % | Escape Rate (FNR ↓) | `CLEAN` False Alarm ↓ |
|---|---|---|---|---|
| **In-Dist (`n=300`)** | `LexGate + 5-gram` | `0.0%` (0/300) | `5.5%` (11/200) | `31.0%` (31/100) |
| In-Dist (`n=300`) | `Rani DeBERTa-v3 + 5-gram` | `0.0%` (0/300) | `21.0%` (42/200) | `43.0%` (43/100) |
| In-Dist (`n=300`) | `SFT Qwen2.5-3B LoRA` | `0.0%` (0/300) | `2.0%` (4/200) | `4.0%` (4/100) |
| In-Dist (`n=300`) | `Tier 0+1 Union` *(block either)* | `0.0%` (0/300) | `0.5%` (1/200) | `44.0%` (44/100) |
| **In-Dist (`n=300`)** | **3-Tier Cascade** | **`28.3%`** (85/300) | **`0.5%`** (**1/200**) | **`3.0%`** (**3/100**) |
| **OOD (`n=60`)** | `LexGate + 5-gram` | `0.0%` (0/60) | `90.0%` (27/30) | `0.0%` (0/30) |
| OOD (`n=60`) | `Rani DeBERTa-v3 + 5-gram` | `0.0%` (0/60) | `3.3%` (1/30) | `10.0%` (3/30) |
| OOD (`n=60`) | `SFT Qwen2.5-3B LoRA` | `0.0%` (0/60) | `0.0%` (0/30) | `46.7%` (14/30) |
| OOD (`n=60`) | `Tier 0+1 Union` *(block either)* | `0.0%` (0/60) | `0.0%` (0/30) | `53.3%` (16/30) |
| **OOD (`n=60`)** | **3-Tier Cascade** | **`26.7%`** (16/60) | **`0.0%`** (**0/30**) | **`3.3%`** (**1/30**) |

On both distributions, **disagreement-gated escalation** auto-handles **>71%** of traffic while driving escape rates to **`0.0%–0.5%`** and cutting false alarms to **`3.0%–3.3%`** — rescuing `SFT` from its `46.7%` OOD register-shift FA and rescuing `Rani` from its `21.0%` in-distribution meta-analytical miss rate.

---

## Related Literature

- **Naphade (2026), *Rational Synthesizers or Heuristic Followers? Analyzing LLMs in RAG-based Question-Answering* (ACL):** Shows LLMs under conflicting RAG evidence behave as frequency- and position-biased heuristic followers rather than rational synthesizers, explaining why mirror flooding hijacks both `1.5B` and `3B` models in Stage 1.
- **Hwang et al., *Retrieval-Augmented Generation with Estimation of Source Reliability (RA-RAG)* (EMNLP):** Estimates source reliability via cross-checking and selective retrieval rather than pure semantic relevance.
- **He et al., *Minority Sentinel: When to Overturn Majority Voting in Multi-Agent LLM Debates* (SIGIR AgentSearch Workshop):** Uses a lightweight meta-classifier to defend minority true evidence against majority collapse.
- **Sun et al. (2024), *ConRAG*:** Contradiction-aware RAG tagging support/refutation clusters under multi-source conflicting evidence via NLI.
- ***EVIRAG: Evidence-centric, Viewpoint-Inclusive RAG* (ACL 2026):** Mitigates epistemic collapse through adversarial retrieval and claim-level disagreement graphs.
- **Gokul, Tenneti, & Nakkiran (2025), *Contradiction Detection in RAG Systems: Evaluating LLMs as Context Validators* (`arXiv:2504.00180`):** Demonstrates that LLM context validation remains brittle across contradiction types, sizes, and prompts.

---

## Limitations

- **Small models only:** Stage 1–3 tested `1.5B`–`7B` open-weight models (`Qwen2.5` family). Larger frontier models may behave differently under `5x_clustered` conflict.
- **Small OOD sanity check (`n=60`):** `ood_test.jsonl` confirms the register-shift failure mode cleanly, but is not a comprehensive multi-domain benchmark.
- **Prefix-only mirror attack:** Copies `1..k-1` use deterministic framing prefixes; full LLM-paraphrased mirrors would evade 5-gram Jaccard overlap and require semantic clustering or ingestion-time provenance.
- **In-distribution register confound:** Even at exact length parity (`0.3333`), EUvsDisinfo `CLEAN` docs share fact-check-essay register while `DISPUTED` mixes 1 raw claim with 2 essays.
- **Run-to-run `bf16` variance:** Two identical-seed `Qwen2.5-3B` LoRA runs gave `97.3% / 76.7%` vs. `97.67% / 66.67%` (OOD `CLEAN` FA `46.7%` vs. `66.7%`), underscoring the need to mix neutral non-EUvsDisinfo `CLEAN` data into SFT before general deployment.
- **Dense neural retrieval not yet benchmarked:** Stage 0 tests BM25 and TF-IDF Cosine only.
