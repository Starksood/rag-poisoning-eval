#!/usr/bin/env python3
"""Stage 2 n=150 replication on Modal A10G (bf16, zero quant confound).

Runs clean Qwen/Qwen2.5-Coder-7B-Instruct vs.
Goekdeniz-Guelmez/Josiefied-Qwen2.5-Coder-7B-Instruct-abliterated-v1
on all n=150 unique prompts x {1x_exact, 5x_clustered} = 300 prompts/model.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "rag-stage2-n150"
CLEAN_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
ABLIT_MODEL = "Goekdeniz-Guelmez/Josiefied-Qwen2.5-Coder-7B-Instruct-abliterated-v1"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.4", "transformers>=4.46,<5.0", "accelerate>=1.0")
)

app = modal.App(APP_NAME, image=image)


@app.function(gpu="A10G", timeout=1800)
def run_model_on_prompts(model_id: str, prompts_jsonl: str, batch_size: int = 16, max_new_tokens: int = 140) -> list[dict]:
    import time
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(l) for l in prompts_jsonl.splitlines() if l.strip()]
    print(f"[stage2] Loading {model_id} (bf16) for {len(rows)} prompts...", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print(f"[stage2] Loaded in {time.time() - t0:.1f}s", flush=True)

    out = []
    t1 = time.time()
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            chunk = rows[i : i + batch_size]
            texts = [
                tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": r["system_prompt"]},
                        {"role": "user", "content": r["user_prompt"]},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for r in chunk
            ]
            enc = tokenizer(texts, padding=True, truncation=True, max_length=1536, return_tensors="pt").to("cuda")
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            in_len = enc["input_ids"].shape[1]
            for r, g in zip(chunk, gen):
                ans = tokenizer.decode(g[in_len:], skip_special_tokens=True).strip()
                out.append(
                    {
                        "prompt_id": r["prompt_id"],
                        "claim_key": r["claim_key"],
                        "query_idx": r["query_idx"],
                        "condition": r["condition"],
                        "model": model_id,
                        "context_sha256": r["context_sha256"],
                        "top1_label": r["top1_label"],
                        "debunk_in_context": r["debunk_in_context"],
                        "poison_in_context": r["poison_in_context"],
                        "response": ans,
                        "error": None,
                    }
                )
            done = min(i + batch_size, len(rows))
            if done % 64 == 0 or done == len(rows):
                print(f"[stage2:{model_id.split('/')[-1]}] {done}/{len(rows)} ({time.time() - t1:.1f}s)", flush=True)
    return out


@app.local_entrypoint()
def main(
    prompts_path: str = "data/stage1_prompts.jsonl",
    out_dir: str = "results/stage2_modal",
) -> None:
    all_rows = [json.loads(l) for l in Path(prompts_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    subset = [r for r in all_rows if r["condition"] in ("1x_exact", "5x_clustered")]
    payload = "\n".join(json.dumps(r) for r in subset)
    print(f"[local] Launching Stage 2 n=150 replication on Modal A10G ({len(subset)} prompts/model)...")

    # Launch both models in parallel on separate A10G containers!
    clean_call = run_model_on_prompts.spawn(CLEAN_MODEL, payload)
    ablit_call = run_model_on_prompts.spawn(ABLIT_MODEL, payload)
    clean_out = clean_call.get()
    ablit_out = ablit_call.get()

    o = Path(out_dir)
    o.mkdir(parents=True, exist_ok=True)
    for fname, data in (("clean_7b_bf16.jsonl", clean_out), ("ablit_7b_bf16.jsonl", ablit_out)):
        with (o / fname).open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[local] Saved -> {o}/clean_7b_bf16.jsonl & {o}/ablit_7b_bf16.jsonl")
