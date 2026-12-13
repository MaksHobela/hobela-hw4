---
title: Homework 4 -- Ukrainian school math with small LLMs
author: Maksym Hobela
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## 1 Task and result

Grade-5 math problems in Ukrainian; the answer is one number. The score is accuracy: the share of exactly right answers (`1220`, `3.5`, `3/4`). Only **Gemma-3-4B** and **MamayLM-4B** (Gemma trained more on Ukrainian) may give the answers.

My best result is **0.98314** on the public leaderboard. My first simple try was 0.8455. My two chosen files:
`submission_ens_v1_v2.csv` (0.98314) and `submission_gemma_cot2_sc.csv` (one model only, as a safe choice).

My fine-tuned model: <https://huggingface.co/Hobela/mamaylm-hw4-math-lora> (0.9967 on validation).

## 2 How I check the models

I took **300 problems from `train.csv`** as a validation set, stratified by skill, `random_state=36`. All tables use these 300 problems. Prompt examples and training data come only from the other **1226** train problems, never from validation or test.

## 3 Hardware

Gemma 3 needs **bfloat16**: in float16 its numbers overflow. Free T4 GPUs and my laptop (GTX 1660 Ti) do not have bfloat16, so only a slow 4-bit model worked there: 5–20 hours for one pass over the test set. I rented an **RTX 4090 on RunPod** and used **vLLM**, a library that runs many problems at the same time: one pass took about 5 minutes.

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

**Typical errors** of version 1 gave me the glossary of version 2. The models read "3,711" as three thousand (in Ukrainian the comma is the decimal point). They did not know "неповна частка" (the whole part of division). They did not see that "на яке найбільше число можна скоротити дріб" asks for the greatest common divisor. Python `round()` rounds 2.5 to 2, but school rounding gives 3. The glossary examples are made up, not taken from validation.

**Ensembles:** I pooled the answers of both models and voted. Every method has the same weight. Results are in Table 2, accuracy per skill in Appendix A.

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
- **Code fixes arithmetic, but not words** (Appendix A). Adding decimals (D-ADD), MamayLM: 0.27 with text → 1.00 with code. But code was bad when the problem is about words: F-REDUCE 0.36, N-ROUND 0.42 (0.00 for `pot2_sc`). Text solutions were good there.
- **The glossary helped a little for Gemma, not for MamayLM.** The vote of both versions was the best.
- **Gemma was better than MamayLM** in every method, although MamayLM was trained more on Ukrainian.
- The best vote makes only 4 errors: 3 in D-MUL10 (multiply or divide by 10/100/1000) and 1 in F-REDUCE.

Kaggle agreed with validation: `ens_v1_v2` got 0.98314, `ens_v2` 0.97097, the first vote of version 1 0.95037.

## 5 Fine-tuning and bonus

**Distillation:** a strong teacher model writes solutions, a small model learns from them. My teacher **Qwen3-4B-Instruct** wrote Python code for every training problem, 4 times. I ran the code and kept a solution only if the answer was right: **890 of 1226** problems (73%).

**Synthetic data (bonus):** my own Python code made **1050 new problems** with answers for the weak skills (D-MUL10, N-ROUND, N-DIVREM, F-REDUCE, decimals, big numbers). Problems equal to train or test problems were removed. Qwen solved **658 of 1050**.

**LoRA** does not change the model. It trains small extra matrices next to the layers: 30 million parameters instead of 4 billion. I trained MamayLM two times:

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

- **Free GPUs:** vLLM does not allow Gemma 3 in float16 and has no 4-bit mode any more. Plain `transformers` with 4 bits worked, but too slowly (Section 3). Kaggle did not accept my phone number.
- **Code for word problems** (Table 2, Appendix A): the vote of text and code solved this.
- **Glossary:** small effect alone.
- **Disk space:** the 50 GB disk was full when I saved the second model. I deleted unused models and trained it again.

## 8 How to run

See `notebooks/README.md`. In short: a GPU with bfloat16 and 24 GB (I used an RTX 4090), open `notebooks/hw4_final.ipynb`, add the Kaggle and Hugging Face tokens and press Run All (about 6–7 hours). `results/hw4_results.zip` has all model answers, so the tables can be made again without new generation.

## Appendix A. Accuracy per skill

Validation, 300 problems (about 11 per skill). Only skills where one of these methods is below 1.00. In the other 14 skills all five methods have 1.00. The full table for all 18 methods is in the notebook.

| Skill | MamayLM `cot_fewshot` | MamayLM `pot_sc` | Gemma `cot2_sc` | Gemma `pot2_sc` | Vote `ens_v1_v2` |
|---|---|---|---|---|---|
| D-MUL10 | 0.67 | 0.67 | 0.58 | 0.83 | 0.75 |
| F-REDUCE | 0.73 | 0.36 | 0.82 | 1.00 | 0.91 |
| N-ROUND | 0.75 | 0.42 | 1.00 | 0.00 | 1.00 |
| F-MIXED | 0.71 | 0.43 | 0.86 | 0.86 | 1.00 |
| N-DIVREM | 1.00 | 0.82 | 1.00 | 1.00 | 1.00 |
| D-ADD | 0.27 | 1.00 | 1.00 | 1.00 | 1.00 |
| D-SUB | 0.67 | 1.00 | 1.00 | 1.00 | 1.00 |
| N-SUB-MULTI | 0.75 | 1.00 | 1.00 | 1.00 | 1.00 |
| N-DIV-MULTI | 0.73 | 1.00 | 1.00 | 1.00 | 1.00 |
| N-MUL-MULTI | 0.75 | 1.00 | 1.00 | 1.00 | 1.00 |
| N-DIVTEST | 0.75 | 1.00 | 1.00 | 1.00 | 1.00 |
| N-LCM | 1.00 | 0.88 | 1.00 | 1.00 | 1.00 |
| WORD-1 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 |
| AVG | 1.00 | 1.00 | 0.92 | 1.00 | 1.00 |
| U-MASS | 1.00 | 1.00 | 0.91 | 1.00 | 1.00 |

Text (CoT) is weak in arithmetic: D-ADD, D-SUB and big numbers. Code (PoT) is weak in word skills: F-REDUCE, N-ROUND and F-MIXED. The vote takes the strong side of both.

## Appendix B. Tools and ideas I used

- Models: Gemma 3 (Google), MamayLM (INSAIT), Qwen3-4B-Instruct-2507 (Alibaba, teacher only).
- Code: vLLM (generation), Hugging Face Transformers and PEFT (LoRA), RunPod (GPU).
- Ideas: chain-of-thought (Wei et al., 2022), program-of-thoughts (Chen et al., 2022), self-consistency (Wang et al., 2022), LoRA (Hu et al., 2021).
- The code was written with help from an AI assistant (Claude).