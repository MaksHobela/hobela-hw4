import os
import sys
import json
import math
import glob
import shutil
import random
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForImageTextToText
from peft import LoraConfig, get_peft_model

parser = argparse.ArgumentParser()
parser.add_argument("--base", required=True)
parser.add_argument("--data", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--epochs", type=float, default=2)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--rank", type=int, default=16)
parser.add_argument("--batch", type=int, default=4)
parser.add_argument("--accum", type=int, default=4)
parser.add_argument("--max_len", type=int, default=1536)
parser.add_argument("--max_steps", type=int, default=0)
args = parser.parse_args()

random.seed(36)
torch.manual_seed(36)
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

tokenizer = AutoTokenizer.from_pretrained(args.base)
model = AutoModelForImageTextToText.from_pretrained(args.base, dtype=dtype).to(device)
model.config.use_cache = False

lora = LoraConfig(
    r=args.rank,
    lora_alpha=args.rank * 2,
    lora_dropout=0.05,
    target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("INFO trainable params:", trainable, flush=True)

with open(args.data, encoding="utf-8") as f:
    rows = [json.loads(l) for l in f]

examples = []
for r in rows:
    user = [{"role": "user", "content": r["prompt"]}]
    full = user + [{"role": "assistant", "content": r["response"]}]
    p_text = tokenizer.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    f_text = tokenizer.apply_chat_template(full, tokenize=False)
    p_ids = tokenizer(p_text, add_special_tokens=False)["input_ids"]
    f_ids = tokenizer(f_text, add_special_tokens=False)["input_ids"]
    if f_ids[:len(p_ids)] != p_ids or len(f_ids) > args.max_len:
        continue
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    examples.append((f_ids, labels))
print("INFO examples:", len(examples), "of", len(rows), flush=True)

steps_per_epoch = math.ceil(len(examples) / (args.batch * args.accum))
total_steps = max(1, int(steps_per_epoch * args.epochs))
if args.max_steps:
    total_steps = min(total_steps, args.max_steps)
warmup = max(1, int(total_steps * 0.03))
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
)


def batches():
    while True:
        order = list(range(len(examples)))
        random.shuffle(order)
        for k in range(0, len(order) - args.batch + 1, args.batch):
            yield [examples[i] for i in order[k:k + args.batch]]


def collate(batch):
    n = max(len(x[0]) for x in batch)
    pad = tokenizer.pad_token_id
    ids = torch.full((len(batch), n), pad)
    labels = torch.full((len(batch), n), -100)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for j, (x, y) in enumerate(batch):
        ids[j, :len(x)] = torch.tensor(x)
        labels[j, :len(y)] = torch.tensor(y)
        mask[j, :len(x)] = 1
    return ids.to(device), labels.to(device), mask.to(device)


model.train()
gen = batches()
print("PROGRESS train", 0, total_steps, flush=True)
for step in range(total_steps):
    loss_sum = 0.0
    for _ in range(args.accum):
        ids, labels, mask = collate(next(gen))
        out = model(input_ids=ids, attention_mask=mask, labels=labels, token_type_ids=torch.zeros_like(ids))
        (out.loss / args.accum).backward()
        loss_sum += out.loss.item() / args.accum
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()
    print("LOSS", step + 1, round(loss_sum, 4), flush=True)
    print("PROGRESS train", step + 1, total_steps, flush=True)

os.makedirs(args.out, exist_ok=True)
model.save_pretrained(f"{args.out}/adapter")
tokenizer.save_pretrained(f"{args.out}/adapter")
merged = model.merge_and_unload()
merged.save_pretrained(f"{args.out}/merged")
tokenizer.save_pretrained(f"{args.out}/merged")

if os.path.isdir(args.base):
    src = args.base
else:
    from huggingface_hub import snapshot_download
    src = snapshot_download(args.base, allow_patterns=["*.json", "*.jinja", "*.model", "*.txt"])
for path in glob.glob(f"{src}/*"):
    name = os.path.basename(path)
    if name.endswith((".json", ".jinja", ".model", ".txt")) and not os.path.exists(f"{args.out}/merged/{name}") and "index" not in name:
        shutil.copy(path, f"{args.out}/merged/{name}")
print("INFO saved", args.out, flush=True)
