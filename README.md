# rag-poisoning-eval

**How often do standard RAG pipelines retrieve real state disinformation as the #1 "fact" — and can a blind conflict gate catch it without cheating on source labels?**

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
