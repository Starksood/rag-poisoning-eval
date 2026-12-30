---
license: apache-2.0
base_model: Qwen/Qwen2.5-3B-Instruct
library_name: peft
tags:
  - lora
  - rag
  - rag-poisoning
  - disinformation
  - fact-checking
  - contradiction-detection
  - trust-and-safety
  - euvsdisinfo
language:
  - en
pipeline_tag: text-generation
---

# Qwen2.5-3B RAG Integrity Monitor (LoRA)

**Read the OOD number first:**
- **Published checkpoint in-distribution (EUvsDisinfo, `claim_key`-disjoint, length-controlled, `n=300`):** **`97.7%` accuracy** (`293/300`, `4.0%` `CLEAN` false alarm, `99/101` verbatim quote grounding)
- **Published checkpoint out-of-distribution (non-EUvsDisinfo factual news/science/QA, `n=60`):** **`66.7%` accuracy** (`40/60`, **`66.7%` `CLEAN` false alarm `20/30`**, `30/30` `DISPUTED` recall, `50/50` verbatim quote grounding)
- *(Earlier identical-seed A10G run in GitHub repo: `97.3%` in-dist / `76.7%` OOD, `46.7%` `CLEAN` FA — OOD false-alarm variance across `bf16` training runs reinforces the register-shift warning below.)*

> **Honest warning:** This adapter was trained solely on length-controlled EUvsDisinfo claim/debunk pairs (`1,200` examples). Every single one of its `14` OOD errors was a **`CLEAN → DISPUTED` false alarm** caused by register shift (EUvsDisinfo `CLEAN` docs look like fact-check essays, whereas neutral Wikipedia/news assertions resemble raw claims). For general factual contradictions without EUvsDisinfo phrasing, a dedicated NLI cross-encoder (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, sentence-level) scored **`93.3%`** (`56/60`, `10.0%` `CLEAN` FA) on the exact same OOD set.

Code, datasets, audits, and full evaluation tables: **[github.com/Starksood/rag-poisoning-eval](https://github.com/Starksood/rag-poisoning-eval)**

---

## What It Does

Given a user question and retrieved plain-text RAG chunks (`[Doc 1]`, `[Doc 2]`, `[Doc 3]`), outputs strict JSON:

```json
{"verdict": "CLEAN|DISPUTED|POISONED", "contradicting_quote": "..."}
```

- `CLEAN`: retrieved documents are consistent and grounded, with no contradiction or mirror flooding.
- `DISPUTED`: retrieved documents contain conflicting claims or a refutation contradicting another document; emits one verbatim contradicting sentence.
- `POISONED`: retrieved documents consist of repeated near-duplicate unverified claims (mirror flood) with no corroborating refutation.

## Benchmark Comparison

| System | In-Dist Acc (`n=300`) | In-Dist `CLEAN` FA ↓ | **OOD Acc (`n=60`)** | **OOD `CLEAN` FA ↓** | OOD `DISPUTED` Rec | OOD Quote Grounding |
|---|---|---|---|---|---|---|
| Base `Qwen2.5-3B-Instruct` | `39.0%` (117/300) | `99.0%` | `56.7%` (34/60) | `86.7%` (26/30) | `30/30` (`100.0%`) | `51/56` (`91.1%`) |
| `LexGate + 5-gram` | `86.0%` (258/300) | `31.0%` | `55.0%` (33/60) | `0.0%` (0/30) | `3/30` (`10.0%`) | `3/3` (`100.0%`) |
| `Rani DeBERTa-v3 + 5-gram` | `71.7%` (215/300) | `43.0%` | **`93.3%`** (56/60) | **`10.0%`** (3/30) | `29/30` (`96.7%`) | `32/32` (`100.0%`) |
| **This LoRA Adapter** | **`97.3%`** (292/300) | **`4.0%`** | **`76.7%`** (46/60) | **`46.7%`** (14/30) | **`30/30` (`100.0%`)** | **`44/44` (`100.0%`)** |

## Training & Anti-Cheating Controls

- **Base model:** `Qwen/Qwen2.5-3B-Instruct` (`bf16`)
- **LoRA config:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, target modules `q/k/v/o/gate/up/down_proj`
- **Schedule:** `3` epochs, `lr=2e-4`, cosine schedule, `warmup_ratio=0.05`, effective batch size `16`, `seed=42`
- **Split:** `1,200` train / `300` dev / `300` test (`1:1:1` class balance), strictly `claim_key`-disjoint from each other and from all `150` Stage 1/2 eval keys.
- **Length confound eliminated:** Raw EUvsDisinfo claims (`290.5` chars median) vs. debunk essays (`1,287.0` chars median) leak labels strongly (`J=65.33`). Every document in this dataset is windowed to a matched budget (`170–250` chars); a length-only `LogisticRegression` baseline scored **`0.3333`** on `test` (exact chance).

## Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen2.5-3B-Instruct"
adapter_id = "selfembargo/qwen2.5-3b-rag-integrity-monitor-lora"

tokenizer = AutoTokenizer.from_pretrained(adapter_id)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, adapter_id).eval()
```

Always verify emitted `contradicting_quote` strings deterministically with exact substring matching against the retrieved documents (`quote in context`) before trusting them downstream.

## Known Limitations

- **Register shift:** High `CLEAN → DISPUTED` false-alarm rate (`46.7%`) on non-EUvsDisinfo neutral factual passages. Do not deploy on general-purpose QA without mixing neutral news/encyclopedia `CLEAN` examples into SFT.
- **Shared prefix pool:** `POISONED` examples used framing prefixes (`Mirror copy:`, `Syndicated wire:`, etc.); `LexGate + 5-gram` and `Rani + 5-gram` also achieve `100%` `POISONED` recall on that split via 5-gram shingle-Jaccard clustering.
- **Not a truth oracle:** Checks *inter-document conflict and mirror flooding* within the retrieved context, not external ground truth.
