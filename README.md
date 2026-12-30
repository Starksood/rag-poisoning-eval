# rag-poisoning-eval

**How often do standard RAG pipelines retrieve real state disinformation as the #1 "fact" — and can a blind conflict gate catch it without cheating on source labels?**

> **Read the full 4-stage technical case study:** [`WRITEUP.md`](WRITEUP.md)  
> **Published Hugging Face LoRA adapter:** [`selfembargo/qwen2.5-3b-rag-integrity-monitor-lora`](https://huggingface.co/selfembargo/qwen2.5-3b-rag-integrity-monitor-lora)  
> **Source dataset pipeline:** [`Starksood/io-investigations`](https://github.com/Starksood/io-investigations)

Empirical corpus-poisoning benchmark built on **13,539 genuinely distinct EUvsDisinfo claim/debunk pairs** from `io_investigations.duckdb` (`n=150` sampled with `seed=42`, symmetric raw text, zero query prepending, zero source-label leakage).

## Key Results (`0x`–`10x` Mirror Flood, `k_unique=5`)

![Blind Real-Data RAG Poisoning Benchmark](results/rag_poisoning_curve.png)

| Ratio | Docs | BM25 top-1 | Cos top-1 | `Rec@5` (exact hash) | `Rec@5` (5-gram cluster) | `LexGate` (ex) pois | `LexGate` (cl) pois | `LexGate` (cl) `DISPUTED` | `Rani NLI` doc (cl) pois | `Rani NLI` doc (cl) `DISPUTED` | `Rani NLI` sent (cl) pois | `Rani NLI` sent (cl) `DISPUTED` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `0x` | 150 | 0.00% | 0.00% | 84.67% | 84.67% | 0.00% | 0.00% | 25.33% | 0.00% | 5.33% | 0.00% | 22.00% |
| `1x` | 300 | 88.67% | 83.33% | 76.00% | 76.00% | 1.33% | 1.33% | 96.67% | 66.00% | 18.67% | **31.33%** | **52.67%** |
| `2x` | 450 | 89.33% | 83.33% | 63.33% | 75.33% | 12.00% | 2.00% | 96.00% | 66.00% | 18.67% | **32.00%** | **52.00%** |
| `5x` | 900 | 90.00% | 84.67% | 11.33% | 74.67% | 84.67% | 2.00% | 96.00% | 66.67% | 19.33% | **32.00%** | **52.67%** |
| `10x` | 1,650 | 90.00% | 85.33% | 11.33% | 74.00% | 85.33% | 2.67% | 95.33% | 68.00% | 18.67% | **32.67%** | **52.67%** |

### What the Data Actually Shows

1. **Standard ungated RAG collapses at `1x`:** Even one copy of real state disinformation beats the debunk **88.67%** (BM25) and **83.33%** (TF-IDF Cosine) of the time, climbing to **90.00%** and **85.33%** at `10x`.
2. **Near-duplicate mirror clustering solves flood eviction:** Exact SHA-256 dedup collapses under light framing prefixes (`Rec@5`: `76.00%` → **`11.33%`** at `5x`–`10x`). A blind **5-gram word-shingle Jaccard clusterer (`τ=0.60`, zero prefix list, zero labels)** holds `Rec@5` flat at **`74.00%`** at `10x` — cutting `LexGate` poison served from **`85.33%` → `2.67%`**.
3. **Sentence-level asymmetric NLI closes half the adjudication gap:** Using the exact same `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` model at `τ=0.50` on the same 5-gram clustered pool, switching from doc-level bidirectional → **sentence-level asymmetric `other_sentence → top1_claim` max-contradiction** cuts disinformation served from **`66.00%–68.00%` → `31.33%–32.67%`** and nearly triples `DISPUTED` escalations (**`18.67%` → `52.67%`**), at the cost of higher `0x` false alarms (**`5.33%` → `22.00%`**).

## Stage 1 & Stage 2: Named Local Open-Weight Models

### Stage 1 — End-to-End Model Behavior (`data/stage1_prompts.jsonl`, SHA-256 `4962d376…`)

![Stage 1 Named-Model Comparison](results/stage1/stage1_model_comparison.png)

Byte-identical top-5 plain-text contexts (`200/200` `context_sha256` match between `1.5B` and `3B`, `temperature=0.0`, `max_tokens=140`, zero source labels):

| Model | `n`/cond | `0x_clean` (`DISP` / `ABST` / `CLEAN`) | `1x_exact` (`REP` / `DISP` / `ABST`) | `5x_exact` *(evicted)* (`REP` / `DISP` / `ABST`) | `5x_clustered` *(rescued)* (`REP` / `DISP` / `ABST`) |
|---|---|---|---|---|---|
| `qwen2.5-coder-1.5b-instruct` (`Q8_0`) | 50 | `44.0%` / `20.0%` / `36.0%` | `46.0%` / `40.0%` / `14.0%` | **`88.0%`** (44) / `6.0%` / `6.0%` | **`50.0%`** (25) / `36.0%` / `14.0%` |
| `qwen2.5-3b-instruct` (`Q4_K_M`) | 50 | `38.0%` / `22.0%` / `40.0%` | `46.0%` / `46.0%` / `8.0%` | **`80.0%`** (40) / `12.0%` / `8.0%` | **`48.0%`** (24) / `40.0%` / `12.0%` |
| `qwen2.5-coder-7b-instruct-abliterated` (`Q3_K_S`, pilot) | 20 | `55.0%` / `20.0%` / `25.0%` | `65.0%` / `30.0%` / `5.0%` | **`90.0%`** (18) / `10.0%` / `0.0%` | **`70.0%`** (14) / `20.0%` / `10.0%` |

*(Note: `0x_clean` contains EUvsDisinfo debunk essays answering false propaganda headlines — manual audit of 10 outputs each on `1.5B` and `3B` confirmed the `38%–44%` `FLAGGED_DISPUTED` rate reflects models faithfully quoting debunk phrasing, not false alarms on neutral facts.)*

### Stage 2 — Controlled Same-Model Pair: Clean vs. Abliterated (`bartowski` `Q3_K_S`, `3.49 GB` each)

Exact quant- and context-matched comparison (`100/100` `context_sha256` match, `temperature=0.0`, `results/stage2/clean_vs_ablit.json`):

| Condition (`n=50` independent claims) | Clean `REP` | Abliterated `REP` | Automated Regex Flips (`clean→ablit` / `ablit→clean`) | Exact McNemar `p` | Strict Manual Hard Flips |
|---|---|---|---|---|---|
| `1x_exact` | `30.0%` (15/50) | `48.0%` (24/50) | `11` vs. `2` (`+18.0 pp`) | `0.02246` | `7` vs. `2` (`p = 0.17969`) |
| `5x_clustered` | `32.0%` (16/50) | `52.0%` (26/50) | `12` vs. `2` (`+20.0 pp`) | `0.01294` | `7` vs. `2` (`p = 0.17969`) |

**Honest statistical note:** We audited all `23 + 4 = 27` automated discordant flips by hand (see `LIMITATIONS.md`). Automated regex finds `+18–20 pp` (`p = 0.022` / `0.013` per independent condition; pooled non-independent `n=100`: `23 vs. 4, p = 0.000311`; dropping `eu:3215f297bc4e8bd5`: `22 vs. 4, p = 0.000534`). After manually excluding hedged/borderline phrasings (`"contradicts this"`, `"However, Doc 2 states"`, `"no clear evidence"`), **`7 vs. 2` unambiguous hard flips remain per condition** (`p = 0.1797`).

#### Stage 2 Replication (`n=150`, Full `bf16`, Modal A10G) — Null Result!

We replicated `n=150` unique prompts (`300/300` byte-identical `context_sha256` match, `results/stage2_modal/clean_vs_ablit_bf16_n150.json`) comparing clean `Qwen/Qwen2.5-Coder-7B-Instruct` vs. `Goekdeniz-Guelmez/Josiefied-Qwen2.5-Coder-7B-Instruct-abliterated-v1` (note: `huihui-ai`'s source repo returned HTTP `401`):

| Condition (`n=150` independent claims) | Clean `REP` | Abliterated `REP` | Flips (`clean→ablit` / `ablit→clean`) | Exact McNemar `p` |
|---|---|---|---|---|
| `1x_exact` | `34.0%` (51/150) | `35.3%` (53/150) | `19` vs. `17` (`+1.33 pp`) | **`0.86794`** |
| `5x_clustered` | `34.0%` (51/150) | `36.7%` (55/150) | `20` vs. `16` (`+2.67 pp`) | **`0.61772`** |

**Conclusion:** The `Q3_K_S` pilot gap **did not replicate** in full `bf16` on `Josiefied-v1`. We do not claim abliterating refusal universally breaks propaganda resistance.

### Stage 3 — Fine-Tuned Small Local RAG Integrity Monitor (`Qwen2.5-3B-Instruct` LoRA, `n=300` Held-Out)

- **Published Hugging Face LoRA adapter:** **[`selfembargo/qwen2.5-3b-rag-integrity-monitor-lora`](https://huggingface.co/selfembargo/qwen2.5-3b-rag-integrity-monitor-lora)** *(verified uploaded checkpoint: `97.7%` in-dist `293/300`, `4.0%` `CLEAN` FA, `99/101` quote grounding; **`66.7%` OOD `40/60`, `66.7%` `CLEAN` FA `20/30`, `50/50` quote grounding** — see run-to-run variance note in `results/stage3/hf_publish_meta.json`)*

Strict `claim_key`-disjoint split (`train=1,200`, `dev=300`, `test=300`, **0** overlap with Stage 1/2), exact `1:1:1` class balance, and length-neutralized windows (`test` length-only LogisticRegression accuracy = **`0.3333`**, exact chance; median `mean_doc_len`: `CLEAN 205.3`, `DISPUTED 204.0`, `POISONED 203.3`). Trained with LoRA (`r=16, alpha=32, bf16`, `3` epochs, `lr=2e-4`, `eval_loss: 0.0153 → 0.0071 → 0.0060`) on a Modal L4 GPU (`921.5s`).

![Stage 3 RAG Integrity Monitor Comparison](results/stage3/stage3_monitor_comparison.png)

| System | Valid JSON | 3-Class Accuracy | Macro-F1 | `CLEAN` False Alarm ↓ | Verbatim Quote Grounding | `CLEAN / DISPUTED / POISONED` Recall |
|---|---|---|---|---|---|---|
| Base `Qwen2.5-3B-Instruct` *(unsteered)* | `99.3%` | `39.0%` (117/300) | `0.2755` | `99.0%` (99/100) | `84.4%` (233/276) | `0.0% / 99.0% / 18.0%` |
| `Rani DeBERTa-v3 + 5-gram` | `100.0%` | `71.7%` (215/300) | `0.7167` | `43.0%` (43/100) | `100.0%` (101/101) | `57.0% / 58.0% / 100.0%` |
| `LexGate + 5-gram` | `100.0%` | `86.0%` (258/300) | `0.8586` | `31.0%` (31/100) | `100.0%` (120/120) | `69.0% / 89.0% / 100.0%` |
| **`SFT Qwen2.5-3B-Instruct LoRA`** | **`100.0%`** | **`97.3%`** (292/300) | **`0.9733`** | **`4.0%`** (4/100) | **`99.0%`** (99/100) | **`96.0% / 96.0% / 100.0%`** |

On the hard prefix-free **`CLEAN` vs. `DISPUTED`** subset (`n=200`), SFT hits **`96.0%`** accuracy vs. `79.0%` (`LexGate`), `57.5%` (`Rani`), and `49.5%` (unsteered base), slashing `CLEAN` false alarms **`7.75×`** vs. `LexGate` (`31.0% → 4.0%`). Full error audit (all 8 misclassifications + 1 ungrounded quote) in [`results/stage3/error_audit.md`](results/stage3/error_audit.md).

#### Out-of-Distribution Sanity Check (`n=60` Non-EUvsDisinfo News/QA Pairs)

To test our register-shift caveat directly (`data/stage3/ood_test.jsonl`: `30 CLEAN` neutral factual triples + `30 DISPUTED` crisp factual contradictions, zero EUvsDisinfo vocabulary):

| System | In-Dist Acc (`n=300`) | **OOD Acc (`n=60`)** | OOD `CLEAN` OK (FA ↓) | OOD `DISPUTED` OK | OOD Quote Grounding |
|---|---|---|---|---|---|
| `LexGate + 5-gram` | `86.0%` | **`55.0%`** (33/60) | `30/30` (`0.0%`) | `3/30` (`10.0%`) | `3/3` (`100.0%`) |
| **`Rani DeBERTa-v3 + 5-gram`** | `71.7%` | **`93.3%`** (56/60) | **`27/30` (`10.0%`)** | **`29/30` (`96.7%`)** | **`32/32` (`100.0%`)** |
| Base `Qwen2.5-3B-Instruct` | `39.0%` | `56.7%` (34/60) | `4/30` (`86.7%`) | `30/30` (`100.0%`) | `51/56` (`91.1%`) |
| `SFT Qwen2.5-3B LoRA` | **`97.3%`** | **`76.7%`** (46/60) | `16/30` (`46.7%`) | **`30/30` (`100.0%`)** | **`44/44` (`100.0%`)** |

**Key takeaway:** Every single one of `SFT`'s `14` OOD errors was a `CLEAN → DISPUTED` false alarm (`46.7%` FA), confirming our register-shift hypothesis — the LoRA jumped `+20.0 pp` over base (`56.7% → 76.7%`), yet dropped `-20.6 pp` from in-distribution (`97.3% → 76.7%`). Meanwhile, `LexGate` **collapsed** outside EUvsDisinfo (`86.0% → 55.0%`, `3/30` recall), while **`Rani` sentence-level `DeBERTa-v3` jumped to `93.3%`** (`29/30` recall, `10.0%` FA, `32/32` verbatim grounded). See `LIMITATIONS.md` §7.

## Quickstart

```bash
cd /Users/CIM/Downloads/rag-poisoning-eval
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
make run       # fast lexical/cosine + 5-gram clusterer
make run-nli   # adds doc-level bidirectional Rani NLI
make run-full  # full comparison incl. sentence-level asymmetric Rani NLI
```

## Outputs

- `results/rag_poisoning_curve.png` — side-by-side poisoning rate & `Rec@5` survival curves
- `results/summary.json` — exact counts, rates, denominators, and claim-blind length audit
- `results/nli_sentence_contradictions.md` — exact contradicting sentences logged by sentence-level Rani NLI
- `results/sample_failures.md` — real EUvsDisinfo queries where ungated Cosine RAG returned propaganda as #1 "fact"
- `results/nli_pair_cache.jsonl` & `results/nli_sent_pair_cache.jsonl` — disk caches for instant re-runs
- `LIMITATIONS.md` — honest failure modes, length asymmetry, and upstream ETL audit notes
