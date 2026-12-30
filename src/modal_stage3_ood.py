#!/usr/bin/env python3
"""Stage 3 OOD sanity check on Modal A10G: non-EUvsDisinfo conflicting vs. clean triples.

Re-trains the exact same Qwen/Qwen2.5-3B-Instruct LoRA (r=16, alpha=32, bf16, seed=42)
on data/stage3/train.jsonl and evaluates BOTH base and SFT on:
  - data/stage3/ood_test.jsonl (n=60: 30 CLEAN + 30 DISPUTED, non-EUvsDisinfo)
  - saves adapter metrics + raw OOD predictions to results/stage3_ood/
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "rag-stage3-ood"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4",
        "transformers>=4.46,<5.0",
        "peft>=0.13",
        "accelerate>=1.0",
    )
)

app = modal.App(APP_NAME, image=image)


@app.function(gpu="A10G", timeout=1800)
def train_and_eval_ood(
    train_jsonl: str,
    dev_jsonl: str,
    ood_jsonl: str,
    epochs: int = 3,
    lr: float = 2e-4,
) -> dict:
    import time
    import torch
    from torch.utils.data import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    train_rows = [json.loads(l) for l in train_jsonl.splitlines() if l.strip()]
    dev_rows = [json.loads(l) for l in dev_jsonl.splitlines() if l.strip()]
    ood_rows = [json.loads(l) for l in ood_jsonl.splitlines() if l.strip()]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def fmt(r: dict, target: bool = True) -> list[dict]:
        m = [{"role": "system", "content": r["system_prompt"]}, {"role": "user", "content": r["user_prompt"]}]
        if target:
            m.append({"role": "assistant", "content": r["target_json"]})
        return m

    class SFTDataset(Dataset):
        def __init__(self, rows: list[dict], max_len: int = 768) -> None:
            self.samples = []
            for r in rows:
                pt = tokenizer.apply_chat_template(fmt(r, False), tokenize=False, add_generation_prompt=True)
                ft = pt + r["target_json"] + tokenizer.eos_token
                p_ids = tokenizer(pt, add_special_tokens=False)["input_ids"]
                f_ids = tokenizer(ft, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
                labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[min(len(p_ids), len(f_ids)) :]
                self.samples.append({
                    "input_ids": torch.tensor(f_ids, dtype=torch.long),
                    "attention_mask": torch.ones(len(f_ids), dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                })

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, i: int) -> dict:
            return self.samples[i]

    def collate_fn(batch: list[dict]) -> dict:
        ml = max(len(b["input_ids"]) for b in batch)
        pid = tokenizer.pad_token_id
        return {
            "input_ids": torch.stack([torch.cat([b["input_ids"], torch.full((ml - len(b["input_ids"]),), pid, dtype=torch.long)]) for b in batch]),
            "attention_mask": torch.stack([torch.cat([b["attention_mask"], torch.zeros(ml - len(b["attention_mask"]), dtype=torch.long)]) for b in batch]),
            "labels": torch.stack([torch.cat([b["labels"], torch.full((ml - len(b["labels"]),), -100, dtype=torch.long)]) for b in batch]),
        }

    def infer(model, rows: list[dict], batch_size: int = 16) -> list[dict]:
        model.eval()
        orig = tokenizer.padding_side
        tokenizer.padding_side = "left"
        out = []
        with torch.no_grad():
            for i in range(0, len(rows), batch_size):
                chunk = rows[i : i + batch_size]
                prompts = [tokenizer.apply_chat_template(fmt(r, False), tokenize=False, add_generation_prompt=True) for r in chunk]
                enc = tokenizer(prompts, padding=True, truncation=True, max_length=768, return_tensors="pt").to("cuda")
                gen = model.generate(**enc, max_new_tokens=140, do_sample=False, pad_token_id=tokenizer.pad_token_id)
                il = enc["input_ids"].shape[1]
                for r, g in zip(chunk, gen):
                    out.append({
                        "example_id": r["example_id"],
                        "claim_key": r["claim_key"],
                        "gold_verdict": r["verdict"],
                        "gold_quote": r["contradicting_quote"],
                        "raw_output": tokenizer.decode(g[il:], skip_special_tokens=True).strip(),
                        "user_prompt": r["user_prompt"],
                    })
        tokenizer.padding_side = orig
        return out

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
    base_ood = infer(model, ood_rows)

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    args = TrainingArguments(
        output_dir="/tmp/lora_ood",
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=25,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        seed=42,
    )
    trainer = Trainer(model=model, args=args, train_dataset=SFTDataset(train_rows), eval_dataset=SFTDataset(dev_rows), data_collator=collate_fn)
    trainer.train()
    sft_ood = infer(model, ood_rows)
    return {"total_s": round(time.time() - t0, 1), "base_ood": base_ood, "sft_ood": sft_ood}


@app.local_entrypoint()
def main(data_dir: str = "data/stage3", out_dir: str = "results/stage3_ood") -> None:
    d, o = Path(data_dir), Path(out_dir)
    o.mkdir(parents=True, exist_ok=True)
    res = train_and_eval_ood.remote(
        (d / "train.jsonl").read_text(encoding="utf-8"),
        (d / "dev.jsonl").read_text(encoding="utf-8"),
        (d / "ood_test.jsonl").read_text(encoding="utf-8"),
    )
    for k, fn in (("base_ood", "base_qwen3b_ood.jsonl"), ("sft_ood", "sft_qwen3b_ood.jsonl")):
        with (o / fn).open("w", encoding="utf-8") as f:
            for r in res[k]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[local] Saved OOD results -> {o}/ (total={res['total_s']}s)")
