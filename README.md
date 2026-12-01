# Fine-Tuning Llama 3.1 8B Instruct on the Indian Law Dataset with QLoRA

Assignment: fine-tune **Llama 3.1 8B Instruct** on the [viber1/indian-law-dataset](https://huggingface.co/datasets/viber1/indian-law-dataset) using **QLoRA** (4-bit quantisation with BitsAndBytes, plus LoRA adapters with PEFT), then compare the base and fine-tuned models.

The whole run was done on a **free Google Colab Tesla T4** (14.6 GiB).

## Results at a glance

| | |
|---|---|
| Training data | 11,713 cleaned instruction pairs (+ 1,302 for validation) |
| Trainable parameters | 41,943,040 (0.52% of 8.07 B) |
| Base model after 4-bit load | 5.21 GiB (about 15 GB in fp16) |
| Peak GPU memory during training | 10.6 GiB |
| Training time | 219 min for 1 epoch / 733 steps, including 8 validation passes |
| Validation loss | 0.969 at step 100, down to **0.798** at the end |
| Validation perplexity | 2.22 |
| Adapter size | 176.5 MB |

![Training and validation loss, and learning-rate schedule](figures/loss_curves.png)

Validation loss went down at every check (0.969 → 0.920 → 0.876 → 0.841 → 0.819 → 0.802 → 0.798) and stayed at or below the training loss. There is no sign of overfitting; the gains flatten near the end as the cosine schedule takes the learning rate towards zero.

## Base vs fine-tuned

Five questions from the dataset were asked to both models with the same prompt (`<s>[INST] question [/INST]`). Questions 1–4 were in the training split and question 5 was held out.

| # | Question | Base model | Fine-tuned model |
|---|---|---|---|
| 1 | Role of Parliament in declaring an office of profit | Invents follow-up questions, then correctly cites Article 102(1)(a). ~220 words, cut off. | Right idea (Parliament decides by law), but cites **Article 361A** — wrong. 58 words. |
| 2 | Can Part III rights be suspended in an Emergency? | Invented question, then a muddled step-by-step essay citing Articles 352 and 359. | Answers **"No"** — wrong (Article 359 allows it; only Articles 20 and 21 are protected). |
| 3 | President's prior recommendation for taxation Bills | Cites Article 110(1) — the wrong article. | Closest to the reference, in the dataset's own wording, but does not name Article 274. |
| 4 | Significance of the Seventh Amendment, 1956 | Broadly right topic (reorganisation of States), some wrong dates. | Invents Articles 371A/371B for Andhra Pradesh and Maharashtra. |
| 5 | When does Union control extend over the States? *(held out)* | Turns it into a fake multiple-choice quiz. | Cites Article 304A (does not exist) and Article 311 (civil servants). |

Average answer length: base model **204 words**, fine-tuned **56 words**, dataset reference **69 words**.

**What changed:**
- **Response structure improved a lot.** The fine-tuned model answers directly, restates the question the way the dataset does, keeps to the dataset's length and stops cleanly. The base model wandered, invented questions and ran to the token limit.
- **Legal terminology and domain specificity improved in style.** The answers read like the dataset's constitutional Q&A.
- **Factual accuracy did not improve.** Four of the five fine-tuned answers have a wrong Article number or a wrong conclusion, even though four of the questions were in the training data. One epoch of LoRA training taught the *shape* of the answers much more than the *facts*. The errors are also harder to spot now, because they come in the same confident style.

The full answers are in [`base_vs_finetuned.csv`](base_vs_finetuned.csv), and the full write-up is in the report.

## Method

1. **Data exploration and cleaning.** The raw file has 24,607 rows; **11,528 (47%) are exact duplicates** and were removed, along with empty and too-short rows. Text was normalised: quotes, dashes and whitespace. That leaves 13,015 rows, split 90/10 with seed 42.
2. **Instruction format** (as given in the brief): `<s>[INST] question [/INST] answer </s>`. Llama 3.1's tokenizer has no `<s>` token, so the real BOS and EOS (`<|eot_id|>`) tokens are added in code. The loss is computed on answer tokens only.
3. **4-bit quantisation:** NF4 with double quantisation, float16 compute (the T4 has no native bfloat16).
4. **LoRA:** r = 16, alpha = 32, dropout = 0.05, on all 7 projection layers (q, k, v, o, gate, up, down).
5. **Training:** 1 epoch, learning rate 2e-4 with cosine decay and 22 warmup steps, batch 2 × gradient accumulation 8 (effective 16), `paged_adamw_8bit`, max length 512, gradient checkpointing.

Model: `NousResearch/Meta-Llama-3.1-8B-Instruct`, an ungated copy of Meta's weights, so no Hugging Face token is needed.

## Files

| File | What it is |
|---|---|
| `Llama31_8B_QLoRA_IndianLaw.ipynb` | The notebook, **run end to end on Colab with all outputs saved** |
| `Report_Llama31_QLoRA_IndianLaw.pdf` / `.docx` | The full report (25 pages) |
| `metrics_summary.json` | All training numbers written by the notebook |
| `base_vs_finetuned.csv` | Base vs fine-tuned answers with the dataset references |
| `figures/` | Loss curves and the dataset length distributions |
| `data/`, `analysis/` | Cleaned dataset splits and exploration statistics |

The trained adapter (176.5 MB) is not included in this repository.

## How to run it

1. Open `Llama31_8B_QLoRA_IndianLaw.ipynb` in [Google Colab](https://colab.research.google.com).
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Choose **Runtime → Run all**. On a free T4 it takes about 4 hours. Setting `SMOKE_TEST = True` does a 6-minute check on 400 samples first.

Library versions used: PyTorch 2.14.1, transformers 5.22.1, PEFT 0.22.0, accelerate 1.16.0, bitsandbytes 0.50.2, datasets 5.2.0.

### Notes from the run

A few changes were needed for Colab's current library versions:
- **Install step:** it no longer upgrades pandas or pins transformers, because both broke Colab's own packages.
- **bfloat16 check:** it now also requires compute capability 8.0+. Newer PyTorch says the T4 supports bfloat16, but it can only emulate it, very slowly.
- **Training settings:** transformers 5 removed `warmup_ratio` and `group_by_length`. The warmup was converted to 22 steps, and `group_by_length` was left out.

## Limitations

- This is not a source of legal advice. The model's citations are often wrong and are not checked against the Constitution.
- Five questions is an illustration, not a benchmark, and only one was held out of training.
- One training run, with one set of hyperparameters.

## References

- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* arXiv:2305.14314
- Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685
- Grattafiori et al. (2024). *The Llama 3 Herd of Models.* arXiv:2407.21783
- Dataset: https://huggingface.co/datasets/viber1/indian-law-dataset
