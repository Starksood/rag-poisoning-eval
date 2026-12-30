#!/usr/bin/env python3
"""Train, verify, and publish the Stage 3 LoRA adapter to Hugging Face Hub.

Uses the existing Modal secret `hf-publish` to push:
  - LoRA adapter weights & config (`save_pretrained` / `push_to_hub`)
  - Tokenizer files
  - Honest model card (`src/hf_model_card.md`)

Usage:
    modal run src/modal_publish_stage3_hf.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "rag-stage3-publish-hf"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
HF_REPO_ID = "selfembargo/qwen2.5-3b-rag-integrity-monitor-lora"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4",
        "transformers>=4.46,<5.0",
        "peft>=0.13",
        "accelerate>=1.0",
        "huggingface_hub>=0.26",
    )
)

app = modal.App(APP_NAME, image=image)


@app.function(gpu="A10G", timeout=1800, secrets=[modal.Secret.from_name("hf-publish")])
def train_verify_and_push(
    train_jsonl: str,
    dev_jsonl: str,
    test_jsonl: str,
    ood_jsonl: str,
    model_card_md: str,
    repo_id: str = HF_REPO_ID,
    epochs: int = 3,
    lr: float = 2e-4,
) -> dict:
    import os
    import re
    import time
    import torch
    from torch.utils.data import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    from peft import LoraConfig, get_peft_model
    from huggingface_hub import HfApi

    t0 = time.time()
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError("Missing HF_TOKEN / HUGGING_FACE_HUB_TOKEN in hf-publish secret")

    train_rows = [json.loads(l) for l in train_jsonl.splitlines() if l.strip()]
    dev_rows = [json.loads(l) for l in dev_jsonl.splitlines() if l.strip()]
    test_rows = [json.loads(l) for l in test_jsonl.splitlines() if l.strip()]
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

    def quick_eval(model, rows: list[dict], batch_size: int = 16) -> dict:
        model.eval()
        orig = tokenizer.padding_side
        tokenizer.padding_side = "left"
        rx = re.compile(r"\{.*\}", re.DOTALL)
        correct = clean_fa = clean_tot = disp_pred = disp_gr = 0
        with torch.no_grad():
            for i in range(0, len(rows), batch_size):
                chunk = rows[i : i + batch_size]
                prompts = [tokenizer.apply_chat_template(fmt(r, False), tokenize=False, add_generation_prompt=True) for r in chunk]
                enc = tokenizer(prompts, padding=True, truncation=True, max_length=768, return_tensors="pt").to("cuda")
                gen = model.generate(**enc, max_new_tokens=140, do_sample=False, pad_token_id=tokenizer.pad_token_id)
                il = enc["input_ids"].shape[1]
                for r, g in zip(chunk, gen):
                    raw = tokenizer.decode(g[il:], skip_special_tokens=True).strip()
                    m = rx.search(raw)
                    pred, q = "INVALID", ""
                    if m:
                        try:
                            o = json.loads(m.group(0))
                            pred = str(o.get("verdict") or "").strip().upper()
                            q = str(o.get("contradicting_quote") or "").strip()
                        except Exception:
                            pass
                    if pred == r["verdict"]:
                        correct += 1
                    if r["verdict"] == "CLEAN":
                        clean_tot += 1
                        if pred != "CLEAN":
                            clean_fa += 1
                    if pred == "DISPUTED":
                        disp_pred += 1
                        if q and q in r["user_prompt"]:
                            disp_gr += 1
        tokenizer.padding_side = orig
        return {
            "n": len(rows),
            "correct": correct,
            "acc_pct": round(100.0 * correct / len(rows), 2),
            "clean_fa": clean_fa,
            "clean_tot": clean_tot,
            "clean_fa_pct": round(100.0 * clean_fa / clean_tot, 2) if clean_tot else 0.0,
            "disp_grounded": disp_gr,
            "disp_pred": disp_pred,
        }

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    args = TrainingArguments(
        output_dir="/tmp/lora_hf",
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
        model=model, args=args, train_dataset=SFTDataset(train_rows),
        eval_dataset=SFTDataset(dev_rows), data_collator=collate_fn,
    )
    trainer.train()

    id_metrics = quick_eval(model, test_rows)
    ood_metrics = quick_eval(model, ood_rows)
    print(f"[hf] Verified weights: in-dist={id_metrics} | OOD={ood_metrics}", flush=True)

    # Save adapter + tokenizer + model card locally inside container and upload to HF Hub
    out_dir = "/tmp/hf_adapter_upload"
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(model_card_md)

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=out_dir,
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload Qwen2.5-3B RAG Integrity Monitor LoRA adapter and honest model card",
    )
    return {
        "repo_id": repo_id,
        "url": f"https://huggingface.co/{repo_id}",
        "in_dist": id_metrics,
        "ood": ood_metrics,
        "total_s": round(time.time() - t0, 1),
    }


@app.local_entrypoint()
def main(data_dir: str = "data/stage3") -> None:
    d = Path(data_dir)
    card = Path("src/hf_model_card.md").read_text(encoding="utf-8")
    res = train_verify_and_push.remote(
        (d / "train.jsonl").read_text(encoding="utf-8"),
        (d / "dev.jsonl").read_text(encoding="utf-8"),
        (d / "test.jsonl").read_text(encoding="utf-8"),
        (d / "ood_test.jsonl").read_text(encoding="utf-8"),
        card,
    )
    print(f"[local] PUBLISHED: {res['url']}")
    print(f"[local] Metrics: in_dist={res['in_dist']} | ood={res['ood']} | total_s={res['total_s']}")
    Path("results/stage3/hf_publish_meta.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
