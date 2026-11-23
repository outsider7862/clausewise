# clausewise

A policy and compliance assistant for consumer Terms of Service, refund and return policies,
warranties and privacy policies. The target behaviour: answer with a structured eligibility
verdict (Yes / No / Conditional), cite the exact clause, and refuse when the policies do not
cover the question.

Course project for DS-462 Generative AI with LLMs, GIK Institute (FCSE). Track 2: Legal and Policy
Compliance Assistant. Author: Akram Khan.

## Status

| Part | State |
|---|---|
| Phase 1: Transformers from scratch (encoder, decoder, encoder-decoder) | **Done**, results below |
| Phase 2: RAG with guardrails (dense, BM25, hybrid retrieval) | Not started |
| Phase 3: QLoRA fine-tuning and Base vs LoRA ablation | Not started |
| Evaluation benchmark (45 test and 15 dev questions) | Not started |
| Gradio app, claim-level citation verification | Not started |

## Headline results: Base vs LoRA

TBD. This table is filled from `results/` once Phases 2 and 3 have been run.

## Demo

TBD (screenshot or GIF of the Gradio app once it exists).

## Architecture

TBD (diagram of the retrieval, generation and guardrail pipeline once Phase 2 exists).

---

## Phase 1: transformers from scratch

Everything below is implemented in PyTorch without `nn.Transformer`, `nn.MultiheadAttention`,
`F.scaled_dot_product_attention` or any pretrained tokenizer or model.

**What is built** (`phase1_transformers/`):

- `tokenizer.py`: byte-pair encoding trained from scratch (8k vocabulary, `[PAD] [UNK] [BOS] [EOS] [CLS] [SEP]`), shared by all three models.
- `modules.py`: sinusoidal positional encoding, one scaled dot-product multi-head attention module used for both self- and cross-attention, Pre-LN encoder and decoder blocks, and boolean padding and causal masks applied before the softmax.
- `models.py`: `EncoderClassifier` (BERT-style, `[CLS]` pooling), `DecoderLM` (GPT-style, tied weights, temperature and top-k sampling) and `Seq2Seq` (T5/BART-style, shared embeddings, greedy decoding with a no-repeat n-gram rule).
- `trainer.py`: AdamW, warmup plus cosine schedule, gradient clipping, fp16 autocast on GPU, best and last checkpoints, resume after a disconnect, early stopping.
- `tests/`: 38 CPU tests covering shapes, causal leakage (changing future tokens must not change earlier outputs), padding invariance, overfit-one-batch for each model, split leakage, shifted targets and checkpoint resume.

All three models use d_model 192, 4 heads, 3 layers and max length 192.

**Tasks and data**

| Model | Task | Data |
|---|---|---|
| Encoder-only | Clause intent: Refund, Privacy, Warranty, Liability, Other | Clauses from consumer policy pages plus sentences of 50 online terms of service (LexGLUE `unfair_tos`, CC BY 4.0), labelled by a teacher LLM from written definitions |
| Decoder-only | Next-token language model on clauses | The same clause pool plus LEDGAR provisions (LexGLUE, CC BY 4.0) for volume |
| Encoder-decoder | Rewrite a legal clause in plain English | Human pairs from Manor and Li (2019) plus teacher-generated pairs, **which are synthetic** |

Splits are by source document with exact duplicates removed first. Teacher-generated labels and pairs
are validated and the drop counts are in `results/phase1/data_report.json` and `pairs_report.json`.

### Results

All numbers are generated from the files in `results/phase1/` by `python -m phase1_transformers.summarize`
(markdown and LaTeX versions are in `results/phase1/tables/`).

| Model | Task | Params | Test result |
|---|---|---|---|
| Encoder-only | Clause intent (5 classes) | 2,871,941 | accuracy 0.755 [0.708, 0.796]; macro-F1 0.619 [0.548, 0.682] |
| Decoder-only | Next-token LM on clauses | 2,870,976 | perplexity 60.7 (uniform baseline 8,000) |
| Encoder-decoder | Clause to plain English | 4,651,776 | perplexity 41.2; ROUGE-L 0.280 (copy-the-clause baseline 0.322) |

Brackets are 95% bootstrap intervals over test clauses.

**Encoder classifier.** The first run overfit badly (validation loss was best at epoch 2, then rose
from 0.76 to 1.8 while training loss went to about zero; macro-F1 0.534). The final run adds early
stopping, dropout 0.2, label smoothing and class weights, and drops fragment lines (dangling list items,
bare headings). Because the fragment filter changed the test split (397 to 383 examples), the two runs are
not a controlled comparison.

| Class | Train n | Test n | F1 first run | F1 final run |
|---|---|---|---|---|
| Refund | 298 | 50 | 0.683 | 0.723 |
| Privacy | 522 | 94 | 0.794 | 0.732 |
| Warranty | 54 | 5 | 0.000 | 0.111 |
| Liability | 111 | 10 | 0.385 | 0.727 |
| Other | 1369 | 224 | 0.808 | 0.804 |

Loss curves and confusion matrices: `results/phase1/encoder/` and `results/phase1/encoder_run1_baseline/`.
Misclassified test clauses with confidences are in `results/phase1/encoder/errors.csv`.

**Decoder.** Training and validation loss fall smoothly (`results/phase1/decoder/loss_curve.png`).
Greedy continuations degenerate into repetition ("shipping shipping shipping ..."), while sampled
continuations (temperature 0.8, top-k 40) are fluent-looking but not meaningful. See
`results/phase1/decoder/sanity_checks.md`.

**Encoder-decoder.** A model of this size trained on about 1.9k pairs learned the style of plain-English
legal text but ignored the input. Adding BART-style denoising pretraining on the clause pool (corrupted
clause in, original clause out) before fine-tuning forced cross-attention to read the source:

| Metric | No pretraining | With pretraining |
|---|---|---|
| Test perplexity | 76.7 | 41.2 |
| ROUGE-L vs reference | 0.235 | 0.280 |
| ROUGE-L, output vs source | 0.213 | 0.330 |

The pretrained model still scores below the trivial baseline of copying the clause unchanged (0.322).
ROUGE-L cannot reliably separate a faithful simplification from a copy, and the baseline is a high bar
if many synthetic targets stay close to the source wording (this was not measured separately). Two verbatim examples from `results/phase1/seq2seq/sanity_checks.md`:

| Clause | Model output |
|---|---|
| The Company shall not be liable for any indirect, incidental or consequential damages arising out of the use of the Service. | The service isn't liable for any indirect damages or consequential damages. |
| The Licensee may terminate this Agreement at any time upon written notice to the Licensor. | The License License Agreement can end this agreement at any time. |

### Limitations (Phase 1)

- **Label noise.** The teacher's labels agree with the author's hand labels on 36 of 50 spot-checked rows
  (72%; `results/phase1/label_spotcheck_filled.csv`). Liability is the noisiest class (5 of 10 agree). Many
  encoder "errors" are clauses the teacher labelled Other that are really about returns, so true accuracy is
  higher than reported but cannot be measured without cleaner labels.
- **Warranty is a tiny class** (54 training and 5 test examples), so its F1 is not reliable. Several Privacy
  clauses from one company's privacy policy are predicted as Warranty, consistent with a company-specific
  shortcut; this was not tested directly.
- **The test split comes from a few documents**, and the bootstrap intervals resample clauses, not
  documents, so they understate the real uncertainty.
- **Pseudo documents for `unfair_tos`.** LexGLUE has no document ids, so blocks of 40 consecutive sentences
  are treated as one document when splitting. This is an approximation and near-duplicate template text may
  cross splits.
- **Simplification data is mostly synthetic** (1,463 teacher-generated pairs against 432 human-written ones),
  below the 3,000 to 5,000 synthetic pairs originally planned. A single teacher model wrote all of them.
- **The seq2seq model does not beat the copy baseline** and its outputs are sometimes garbled.

---

## Phase 2 and Phase 3

TBD. RAG pipeline design, guardrails, QLoRA configuration and the evaluation methodology will be written
here from the code and results once they exist.

## Reproduce Phase 1 on Colab

1. Use a T4 GPU runtime. In Colab Secrets add `GROQ_API_KEY` (and `GITHUB_TOKEN` while the repository is private).
2. Save the policy pages that cannot be fetched automatically into `MyDrive/ds462/raw/manual/` as `.html`, `.pdf` or `.txt`.
3. Open `notebooks/01_phase1_transformers.ipynb` and run the cells in order: tests, data build, teacher
   labelling (resumable after a quota stop), the hand spot check, pair building, then the three trainers.
4. Each trainer takes `--fresh` to ignore old checkpoints; `train_seq2seq` also takes `--no-pretrain` for the ablation.
5. Every training script has a `--smoke` flag that runs end to end on CPU in under two minutes with toy data.

Teacher and judge model ids live in `configs/llm.yaml`; API keys come from environment variables or Colab Secrets.

## Repository structure

```
common/                 paths, seeding, logging, plotting, rate-limited cached LLM client
configs/                YAML settings per phase and for the LLM roles
phase1_transformers/    tokenizer, modules, models, trainers, data builders, tests, summary script
phase2_rag/             corpus list and fetch script (the rest is Phase 2)
notebooks/              thin Colab drivers
results/phase1/         metrics, plots, sanity checks, tables
```

## References and acknowledgements

- Attention and Pre-LN transformer patterns informed by Rush et al., *The Annotated Transformer* (Harvard NLP), and Karpathy's *minGPT*.
- Denoising pretraining follows the idea of Lewis et al., *BART* (2020), implemented from scratch here.
- Datasets: LexGLUE (Chalkidis et al., 2022; CC BY 4.0) including UNFAIR-ToS (Lippi et al., 2019) and LEDGAR (Tuggener et al., 2020); Plain English Summarization of Contracts (Manor and Li, 2019).
- Raw policy documents are not redistributed; `phase2_rag/corpus/sources.csv` lists their sources.

## Author

Akram Khan, GIK Institute of Engineering Sciences and Technology, DS-462.
