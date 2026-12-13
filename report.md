---
title: Homework 4 -- Ukrainian school math with small LLMs
author: Maksym Hobela
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## 1 Task and result

Every problem is a grade-5 math problem in Ukrainian. The answer is one number. The score is accuracy: the share of answers that are exactly right (`1220`, `3.5`, `3/4`). Only two models may give the answers: **Gemma-3-4B** and **MamayLM-4B** (the same model, trained more on Ukrainian).

My best result is **0.98314** on the public leaderboard. My first simple try was 0.8455. My two chosen files:
`submission_ens_v1_v2.csv` (0.98314) and `submission_gemma_cot2_sc.csv` (one model only, as a safe choice).

My fine-tuned model: <https://huggingface.co/Hobela/mamaylm-hw4-math-lora> (0.9967 on validation).

## 2 How I check the models

I took **300 problems from `train.csv`** as a validation set. The split is stratified by skill (every skill has the same share) with `random_state=36`. All tables below use these 300 problems. The other **1226** train problems are the only source of prompt examples and training data. Validation and test problems are never used for training.

## 3 Hardware

Gemma 3 does not work well in float16 (the numbers overflow), so it needs **bfloat16**. Free GPUs (T4 on Colab and Kaggle) and my laptop GPU (GTX 1660 Ti, 6 GB) do not have bfloat16. A 4-bit model on a T4 took about 5 seconds per problem, so one pass over the test set took about 5 hours. On the laptop it was about 20 hours.

So I rented an **RTX 4090 on RunPod** and used **vLLM**, a library that runs many problems at the same time. One pass over the test set took about 5 minutes. All work cost less than $10.

## 4 Prompting

I tried 7 ways to ask the models (Table 1).

**Table 1. The 7 prompting methods**

| Name | What the model does |
|---|---|
| `cot_zero` | **Chain-of-thought (CoT):** solves step by step in text, no examples |
| `cot_fewshot` | CoT + **few-shot:** 3 solved problems of the same skill, with hints and typical errors |
| `pot_fewshot` | **Program-of-thought (PoT):** writes Python code; we run it and take the printed number |
| `pot_sc` | PoT + **self-consistency:** 8 answers with temperature 0.7, the most common answer wins |
| `cot2_fewshot` | CoT + a **glossary** of Ukrainian math words + 5 examples |
| `cot2_sc` | `cot2_fewshot` + 4 answers and a vote |
| `pot2_sc` | PoT + glossary + rounding rules + 5 examples + 8 answers and a vote |

The glossary (version 2) came from the errors of version 1. The models read "3,711" as three thousand (in Ukrainian the comma is the decimal point). They did not know "неповна частка" (the whole part of division) or that "на яке найбільше число можна скоротити дріб" asks for the greatest common divisor. Python `round()` rounds 2.5 to 2, but school rounding gives 3. All glossary examples are made up, not taken from validation.

**Ensembles.** I also pooled the answers of both models and voted. Every method has the same weight in the vote. All results are in Table 2.

**Table 2. Prompting results: accuracy on 300 validation problems** (in the notebook: Table 1)

| Method | MamayLM | Gemma |
|---|---|---|
| `cot_zero` | 0.853 | 0.917 |
| `cot_fewshot` | 0.877 | 0.940 |
| `pot_fewshot` | 0.837 | 0.850 |
| `pot_sc` | 0.917 | 0.933 |
| `cot2_fewshot` | 0.843 | 0.947 |
| `cot2_sc` | 0.933 | **0.967** |
| `pot2_sc` | 0.913 | 0.950 |
| **Vote of both models, all methods (`ens_v1_v2`)** | **0.987** | |
| Vote of both models, version 2 only (`ens_v2`) | 0.980 | |

What I learned from Table 2:

- **Voting helps the most.** One answer → vote: MamayLM `cot2` 0.843 → 0.933, `pot` 0.837 → 0.917.
- **Code fixes arithmetic, but not words.** Adding decimals (D-ADD) for MamayLM: 0.27 with text → 1.00 with code. But code was bad when the problem is about words: F-REDUCE 0.27, N-ROUND 0.42 (even 0.00 for `pot2_sc`). Text solutions were good there.
- **The glossary helped a little for Gemma, not for MamayLM.** The vote of both versions was the best.
- **Gemma was better than MamayLM** in every method, although MamayLM was trained more on Ukrainian.
- The best vote makes only 4 errors: 3 in D-MUL10 (multiply or divide by 10/100/1000) and 1 in F-REDUCE.

Kaggle agreed with validation: `ens_v1_v2` got 0.98314, `ens_v2` 0.97097, the first vote of version 1 0.95037.

## 5 Fine-tuning and bonus

**Distillation.** A strong model (teacher) writes solutions and a small model learns from them. My teacher was **Qwen3-4B-Instruct** (allowed only as a teacher). It wrote Python code for every training problem, 4 times. I ran the code and kept a solution only if the answer was right. Qwen solved **890 of 1226** problems (73%).

**Synthetic data (bonus).** My own Python code made **1050 new problems** for the weak skills: D-MUL10, N-ROUND, N-DIVREM, F-REDUCE, decimals and big numbers. My code also computed the answers. I removed every problem that was the same as a train or test problem. Qwen solved **658 of 1050**.

**LoRA.** LoRA does not change the model. It trains small extra matrices next to the model layers: 30 million parameters instead of 4 billion. I trained MamayLM two times:

- `ft_distill`: train problems only (887 examples, 112 steps, loss 0.72 → 0.20)
- `ft_distill_synth`: train + synthetic (1515 examples, 190 steps, loss 0.77 → 0.17)

Settings: rank 16, alpha 32, dropout 0.05, all attention and MLP layers, learning rate 1e-4, 2 epochs, batch 16, bfloat16. The prompt is the PoT prompt with the glossary, without examples. Base MamayLM with the same prompt is the fair comparison (Table 3).

**Table 3. Fine-tuning results: accuracy on 300 validation problems** (in the notebook: Table 2). Weak skills = D-MUL10, N-ROUND, N-DIVREM, F-REDUCE.

| Model | 1 answer | 8 answers + vote | Weak skills (vote) |
|---|---|---|---|
| Base MamayLM, same prompt | 0.890 | 0.937 | 0.68 |
| `ft_distill` | 0.980 | **0.997** | 0.98 |
| `ft_distill_synth` | **0.983** | **0.997** | **1.00** |

What I learned from Table 3:

- **Fine-tuning helps a lot:** 0.890 → 0.980 with one answer, 0.937 → 0.997 with a vote. One fine-tuned model is better than the best prompting vote of two models (0.987).
- **Synthetic data helps the weak skills:** 0.98 → 1.00. The total score changes very little (0.980 → 0.983), because the weak skills are only 46 of 300 problems.
- 300 problems are a small set: 0.997 and 0.987 differ by only 3 problems. The gap to the base model is big and clear.

The fine-tuned model was ready after the Kaggle deadline, so it is not one of my chosen files.

## 6 Final comparison

**Table 4. The best result of each step** (all methods together are in the notebook: Table 3)

| Step | Method | Validation | Kaggle (public) |
|---|---|---|---|
| First simple try | MamayLM, CoT + 3 examples | — | 0.8455 |
| Best prompting, one model | Gemma `cot2_sc` | 0.967 | — |
| Best prompting, vote of two models | `ens_v1_v2` | 0.987 | **0.98314** |
| Base MamayLM, code prompt + vote | `mamay pot_ft_sc` | 0.937 | — |
| **Fine-tuned MamayLM + vote** | `ft_distill_synth pot_ft_sc` | **0.997** | — (after deadline) |

The biggest steps were: the vote of many answers (+2–9 points), the vote of two models (+2 points) and fine-tuning (+6 points over the same base model).

## 7 What did not work

- **Colab and Kaggle:** vLLM does not allow Gemma 3 in float16, and new vLLM has no 4-bit (bitsandbytes) mode. Kaggle did not accept my phone number, so I could not use its two GPUs.
- **Laptop and T4 with plain `transformers`:** they work, but they are too slow (5–20 hours for one pass).
- **Code for word problems:** see Table 2 and Section 4. The vote of text and code solved this.
- **Glossary:** small effect alone.
- **Disk space:** the 50 GB disk was full when I saved the second fine-tuned model. I deleted unused models and trained it again.

## 8 How to run

See `notebooks/README.md`. In short: an RTX 4090 (or any GPU with bfloat16 and 24 GB), open `notebooks/hw4_final.ipynb`, add the Kaggle and Hugging Face tokens, Run All. It takes about 6–7 hours. The notebook makes three tables: Table 1 (prompting), Table 2 (fine-tuning) and Table 3 (everything together). `results/hw4_results.zip` has all model answers, so the tables can be made again without a GPU for generation.