import os
import sys
import json
import argparse
from vllm import LLM, SamplingParams

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--tasks", required=True)
parser.add_argument("--multimodal", action="store_true")
parser.add_argument("--chunk", type=int, default=512)
args = parser.parse_args()

with open(args.tasks, encoding="utf-8") as f:
    tasks = json.load(f)

kwargs = dict(model=args.model, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.9)
if args.multimodal:
    kwargs["limit_mm_per_prompt"] = {"image": 0}
llm = LLM(**kwargs)

for task in tasks:
    out = {}
    if os.path.exists(task["out"]):
        with open(task["out"], encoding="utf-8") as f:
            out = json.load(f)
    todo = [x for x in task["items"] if x["id"] not in out]
    total = len(task["items"])
    done = total - len(todo)
    print("PROGRESS", task["name"], done, total, flush=True)
    params = SamplingParams(**task["params"])
    extra = {"chat_template_kwargs": task["chat_kwargs"]} if task.get("chat_kwargs") else {}
    for k in range(0, len(todo), args.chunk):
        part = todo[k:k + args.chunk]
        chats = [[{"role": "user", "content": x["prompt"]}] for x in part]
        results = llm.chat(chats, params, use_tqdm=False, **extra)
        for x, r in zip(part, results):
            out[x["id"]] = [c.text for c in r.outputs]
        with open(task["out"] + ".tmp", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        os.replace(task["out"] + ".tmp", task["out"])
        done += len(part)
        print("PROGRESS", task["name"], done, total, flush=True)
