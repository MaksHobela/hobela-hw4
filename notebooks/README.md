# How to run the code

All code for HW4 is in this folder. The report is in `../report.md`.

## Files

| File | What it is |
|---|---|
| `hw4_final.ipynb` | Main notebook. Part 1: prompting (Table 1). Part 2: fine-tuning and bonus (Table 2). Part 3: final results and submission files (Table 3). |
| `gen_worker.py` | Runs one model with vLLM and saves all answers. |
| `train_lora.py` | LoRA training of MamayLM. Saves the adapter and the merged model. |
| `experiments/hw4_experiments_v1.ipynb` | First version of the prompting experiments, with outputs. Version 2 and everything else are in `hw4_final.ipynb`. |

The notebook writes `gen_worker.py` and `train_lora.py` itself (`%%writefile` cells), so you only need to upload `hw4_final.ipynb`.

Other folders:

- `../data/` — synthetic problems (`synthetic.csv`) and the two training sets for LoRA (`data_ft_*.jsonl`)
- `../submissions/` — the two final Kaggle submissions
- `../results/hw4_results.zip` — all model outputs (see "Run without generation" below)
- Fine-tuned model: https://huggingface.co/Hobela/mamaylm-hw4-math-lora

## Hardware

We ran everything on **1x NVIDIA RTX 4090 (24 GB) on RunPod**. The full notebook took about 6–7 hours and cost less than $10.

**Please use the same kind of GPU.** You need:

- an NVIDIA GPU with **bfloat16** support and **at least 24 GB** of memory (RTX 3090, RTX 4090, L4, A100 or H100)
- Linux (vLLM does not run on Windows)
- **at least 80 GB** of free disk space (each model is 8–9 GB: MamayLM, Gemma, Qwen and two fine-tuned models)

Why not a free GPU:

- vLLM does not allow Gemma 3 in float16 (numerical instability). It needs bfloat16 or float32.
- Free Colab and Kaggle GPUs (T4) and older GPUs (for example GTX 1660 Ti) have no bfloat16, and float32 does not fit into memory.
- The only way there is a 4-bit model with plain `transformers`. We tried it: about 5 seconds per problem on a T4, so one pass over the test set takes about 5 hours. The full notebook would take about 10 days on a T4 and about 40 days on a GTX 1660 Ti.
- On an RTX 4090 with vLLM, one pass over the test set takes about 5 minutes.

## Quick start (copy and paste)

Create a pod first (step 1 below). Then in Jupyter open File → New → Terminal and paste this. Put your own tokens in the first two lines.

```bash
export KAGGLE_API_TOKEN="your Kaggle token"
export HF_TOKEN="your Hugging Face read token"

cd /workspace
git clone https://github.com/YOUR_GITHUB_USERNAME/hobela-hw4.git
cd hobela-hw4/notebooks

pip install -q --ignore-installed PyJWT
pip install -q vllm kaggle pandas scikit-learn ipywidgets peft accelerate huggingface_hub nbconvert

kaggle competitions download -c ukrainian-school-math-slm-hw4-ucu-ai-2026
unzip -o -q ukrainian-school-math-slm-hw4-ucu-ai-2026.zip -d data
```

Optional: reuse our saved model outputs, so the notebook does not generate them again:

```bash
unzip -o -q ../results/hw4_results.zip
```

Run the whole notebook in the background (it keeps running if you close the browser):

```bash
nohup jupyter nbconvert --to notebook --execute hw4_final.ipynb --output hw4_final_run.ipynb --ExecutePreprocessor.timeout=-1 > run.log 2>&1 &
```

Check progress with `tail -f run.log`. When it is done, open `hw4_final_run.ipynb` to see Tables 1–3. Submission files are in `submissions/`.

If your Kaggle token is the old type (from `kaggle.json`, it does not start with `KGAT_`), use `export KAGGLE_USERNAME="..."` and `export KAGGLE_KEY="..."` instead of `KAGGLE_API_TOKEN`.

You can also skip the last command, open `hw4_final.ipynb` in Jupyter and click Run All.

## How to run step by step (RunPod)

1. **Create a pod.** RunPod → Pods → Deploy. GPU: RTX 4090. Template: Runpod PyTorch. Edit Template → Container Disk: 80 GB. Pricing: On-Demand. Click Deploy.
2. **Open Jupyter.** Click the pod → Connect → Jupyter Lab (port 8888). Wait until it is "Ready". Some networks (for example university firewalls) block `*.proxy.runpod.net`. If the page does not open, use another network.
3. **Upload** `hw4_final.ipynb` in Jupyter.
4. **Tokens.** Fill the token cell:
   - `KAGGLE_TOKEN`: Kaggle → Settings → API → Create New Token. Join the competition first.
   - `HF_TOKEN`: Hugging Face → Settings → Access Tokens → Read token. Accept the Gemma license at https://huggingface.co/google/gemma-3-4b-it with the same account.
   - `HF_WRITE_TOKEN` and `HF_REPO` (optional): only to publish the fine-tuned model. The token type must be Write.
5. **Run All.** The first cell installs the packages. It also fixes the RunPod error "Cannot uninstall PyJWT".
6. **Results.** Tables 1–3 are in the notebook. Submission files are in `submissions/`. The last cell makes zip files to download.
7. **Stop paying.** When you are done, download the files and click Terminate on the pod.

The notebook shows only progress bars. Every model runs in its own process, so the GPU memory is free after each step.

## If something stops

All outputs are saved in `results/` and `ft/` after every chunk. Run the cells again and the notebook continues where it stopped. Finished work is not done again.

- **"No space left on device":** run `!rm -rf hf_cache/hub/blobs hf_cache/hub/models--*`. Models are downloaded again when needed (on RunPod this takes seconds).
- **"CUDA out of memory" during training:** set `FT_MAX_LEN = 1024` or `FT_BATCH = 1` in the settings cell.

## Run without generation

`../results/hw4_results.zip` has all outputs of all models. Unzip it into this folder (it makes `results/`). Then the notebook reuses these outputs and does not generate them again. Only the LoRA training runs again (about 1 hour), because the merged models are too big for GitHub.

## Reproducibility

- Validation: 300 problems from `train.csv`, stratified by skill, `random_state=36`.
- Prompt examples and training data come only from the other 1226 train problems. Validation and test problems are never used for training.
- Greedy decoding uses temperature 0. Sampling uses temperature 0.7, top_p 0.95 and seed 36.
- On a different GPU a few answers can be different, because GPUs round numbers in slightly different ways.

## Final Kaggle submissions

| File | Method | Validation | Public LB |
|---|---|---|---|
| `submission_ens_v1_v2.csv` | vote of MamayLM and Gemma, all prompting strategies | 0.9867 | 0.98314 |
| `submission_gemma_cot2_sc.csv` | Gemma only, chain-of-thought with glossary, 4 samples + vote | 0.9667 | — |