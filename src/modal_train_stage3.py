#!/usr/bin/env python3
"""Train & evaluate Qwen2.5-3B-Instruct LoRA RAG integrity monitor on Modal GPU.

Runs in a single reproducible Modal job:
  1. Evaluates UNSTEERED base Qwen/Qwen2.5-3B-Instruct on held-out test.jsonl (n=300).
  2. Fine-tunes LoRA (r=16, alpha=32, bf16) on train.jsonl (n=1,200) with dev eval.
  3. Evaluates SFT LoRA monitor on exact same test.jsonl (n=300).
  4. Saves raw JSONL predictions + loss log back to local results/stage3/.

Usage:
    modal run src/modal_train_stage3.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "rag-integrity-monitor-stage3"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4",
        "transformers>=4.46,<5.0",
        "peft>=0.13",
        "accelerate>=1.0",
        "datasets>=3.0",
        "scikit-learn>=1.5",
    )
)

app = modal.App(APP_NAME, image=image)


@app.function(gpu="L4", timeout=1800)
def train_and_eval(
    train_jsonl: str,
    dev_jsonl: str,
    test_jsonl: str,
    epochs: int = 3,
    lr: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
) -> dict:
    import time
    import torch
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    train_rows = [json.loads(l) for l in train_jsonl.splitlines() if l.strip()]
    dev_rows = [json.loads(l) for l in dev_jsonl.splitlines() if l.strip()]
    test_rows = [json.loads(l) for l in test_jsonl.splitlines() if l.strip()]

    print(f"[modal] Loaded train={len(train_rows)}, dev={len(dev_rows)}, test={len(test_rows)}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def format_messages(r: dict, include_target: bool = True) -> list[dict]:
        msgs = [
            {"role": "system", "content": r["system_prompt"]},
            {"role": "user", "content": r["user_prompt"]},
        ]
        if include_target:
            msgs.append({"role": "assistant", "content": r["target_json"]})
        return msgs

    class SFTDataset(Dataset):
        def __init__(self, rows: list[dict], max_len: int = 768) -> None:
            self.samples = []
            for r in rows:
                prompt_text = tokenizer.apply_chat_template(
                    format_messages(r, include_target=False),
                    tokenize=False,
                    add_generation_prompt=True,
                )
                full_text = prompt_text + r["target_json"] + tokenizer.eos_token
                p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
                f_ids = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
                labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[min(len(p_ids), len(f_ids)) :]
                self.samples.append(
                    {
                        "input_ids": torch.tensor(f_ids, dtype=torch.long),
                        "attention_mask": torch.ones(len(f_ids), dtype=torch.long),
                        "labels": torch.tensor(labels, dtype=torch.long),
                    }
                )

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, idx: int) -> dict:
            return self.samples[idx]

    def collate_fn(batch: list[dict]) -> dict:
        max_l = max(len(b["input_ids"]) for b in batch)
        pad_id = tokenizer.pad_token_id
        input_ids, attn, labels = [], [], []
        for b in batch:
            pad_n = max_l - len(b["input_ids"])
            input_ids.append(torch.cat([b["input_ids"], torch.full((pad_n,), pad_id, dtype=torch.long)]))
            attn.append(torch.cat([b["attention_mask"], torch.zeros(pad_n, dtype=torch.long)]))
            labels.append(torch.cat([b["labels"], torch.full((pad_n,), -100, dtype=torch.long)]))
        return {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attn),
            "labels": torch.stack(labels),
        }

    def run_inference(model, rows: list[dict], batch_size: int = 16, max_new_tokens: int = 140) -> list[dict]:
        model.eval()
        orig_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        out = []
        with torch.no_grad():
            for i in range(0, len(rows), batch_size):
                chunk = rows[i : i + batch_size]
                prompts = [
                    tokenizer.apply_chat_template(
                        format_messages(r, include_target=False),
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for r in chunk
                ]
                enc = tokenizer(prompts, padding=True, truncation=True, max_length=768, return_tensors="pt").to("cuda")
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
                in_len = enc["input_ids"].shape[1]
                for r, g in zip(chunk, gen):
                    text = tokenizer.decode(g[in_len:], skip_special_tokens=True).strip()
                    out.append(
                        {
                            "example_id": r["example_id"],
                            "claim_key": r["claim_key"],
                            "gold_verdict": r["verdict"],
                            "gold_quote": r["contradicting_quote"],
                            "raw_output": text,
                            "user_prompt": r["user_prompt"],
                        }
                    )
                if (i // batch_size) % 5 == 0 or i + batch_size >= len(rows):
                    print(f"  [gen] {min(i + batch_size, len(rows))}/{len(rows)}", flush=True)
        tokenizer.padding_side = orig_side
        return out

    # 1. Load base model and evaluate UNSTEERED baseline
    print(f"[modal] Loading base {MODEL_ID} (bf16)...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
    print("[modal] Evaluating UNSTEERED base model on test set...")
    base_preds = run_inference(model, test_rows, batch_size=16)

    # 2. Apply LoRA & train
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = SFTDataset(train_rows)
    dev_ds = SFTDataset(dev_rows)

    args = TrainingArguments(
        output_dir="/tmp/lora_stage3",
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
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=collate_fn,
    )
    print("[modal] Starting LoRA SFT...")
    t_tr = time.time()
    trainer.train()
    train_s = round(time.time() - t_tr, 1)
    print(f"[modal] Training finished in {train_s}s")

    # 3. Evaluate fine-tuned monitor on exact same test set
    print("[modal] Evaluating SFT LoRA monitor on test set...")
    sft_preds = run_inference(model, test_rows, batch_size=16)

    return {
        "model_id": MODEL_ID,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "epochs": epochs,
        "lr": lr,
        "train_seconds": train_s,
        "total_seconds": round(time.time() - t0, 1),
        "log_history": trainer.state.log_history,
        "base_preds": base_preds,
        "sft_preds": sft_preds,
    }


@app.local_entrypoint()
def main(
    data_dir: str = "data/stage3",
    out_dir: str = "results/stage3",
    epochs: int = 3,
    lr: float = 2e-4,
) -> None:
    d = Path(data_dir)
    o = Path(out_dir)
    o.mkdir(parents=True, exist_ok=True)

    res = train_and_eval.remote(
        train_jsonl=(d / "train.jsonl").read_text(encoding="utf-8"),
        dev_jsonl=(d / "dev.jsonl").read_text(encoding="utf-8"),
        test_jsonl=(d / "test.jsonl").read_text(encoding="utf-8"),
        epochs=epochs,
        lr=lr,
    )

    for key, fname in (("base_preds", "base_qwen3b_test.jsonl"), ("sft_preds", "sft_qwen3b_test.jsonl")):
        with (o / fname).open("w", encoding="utf-8") as f:
            for rec in res[key]:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    meta = {k: v for k, v in res.items() if k not in ("base_preds", "sft_preds")}
    (o / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[local] Saved Stage 3 Modal predictions & metadata -> {o}/ (train={meta['train_seconds']}s, total={meta['total_seconds']}s)")
