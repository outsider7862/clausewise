# clausewise

A policy and compliance assistant for consumer Terms of Service, refund and return policies,
warranties and privacy policies. The target behaviour: answer with a structured eligibility
verdict (Yes / No / Conditional), cite the exact clause, and refuse when the policies do not
cover the question.

Course project for DS-462 Generative AI with LLMs, GIK Institute (FCSE). Track 2: Legal and Policy
Compliance Assistant. Authors: Akram Khan (2023370) and Muhammad Sufyan (2023523).

## Status

| Part | State |
|---|---|
| Phase 1: Transformers from scratch (encoder, decoder, encoder-decoder) | **Done**, results below |
| Phase 2: RAG with guardrails (dense, BM25, hybrid retrieval) | Built and evaluated for the base model on a hand-verified benchmark (results below) |
| Phase 3: QLoRA fine-tuning and Base vs LoRA ablation | Dataset built, adapter trained, ablation run on the test set, including judge-scored metrics (results below) |
| Evaluation benchmark (45 test and 15 dev questions) | Built, hand-verified and used |
| Gradio app, claim-level citation verification | Built and run on Colab with the adapter; claim support rates for both conditions below |

## Headline results: Base vs LoRA

Same 45 hand-verified test questions, same cached retrieval (structure-aware chunks, hybrid, k=4), same prompt, greedy
decoding and tau = 0.68. Only the adapter differs: the base condition runs the same weights with the adapter switched off.
Source: `results/phase3/ablation_r16_a32_test.md` (the judge rows were scored by `gemini-3.5-flash-lite` on the questions each condition answered; see the limitations).

| Metric | Base + RAG | LoRA + RAG |
|---|---|---|
| JSON validity | 1.000 | 1.000 |
| Schema compliance | 0.757 | 0.973 |
| Eligibility accuracy (all 45) | 0.267 | 0.489 |
| Eligibility accuracy (25 eligibility questions) | 0.160 | 0.360 |
| Citation precision | 0.517 | 0.655 |
| Citation recall | 0.650 | 0.594 |
| Invented-id rate (strict) | 0.324 | 0.034 |
| Correct-refusal rate (10 should-refuse) | 0.800 | 1.000 |
| False-refusal rate (35 answerable) | 0.429 | 0.086 |
| ROUGE-L vs gold answer | 0.265 | 0.343 |
| Mean latency per question (s) | 2.5 | 6.7 |
| Claims supported by their cited text (local NLI; 30 claims checked for Base, 74 for LoRA) | 0.300 | 0.365 |
| Exception recall (judge; 11 and 12 questions scored) | 0.091 | 0.361 |
| Faithfulness (judge; 32 and 33 answers scored) | 0.594 | 0.790 |

The claim-support row comes from `results/phase3/r16_a32_{base,peft}_test_nli.json`: every claim of every answered question is
scored against the chunks it cites by `cross-encoder/nli-deberta-v3-base` (threshold 0.5). It is a proxy, not a verdict: the two
conditions answer different questions (Base refuses far more often, so fewer claims are checked), and 12 of Base's 30 claims
had no readable citation at all, which counts as unsupported. Free-form answer sentences score low even when correct; the
conditions and exceptions are the more reliable signal.

Paired bootstrap over the 45 questions (LoRA minus base): eligibility accuracy +0.222, 95% interval [0.111, 0.356]; schema
compliance (counting gated refusals as compliant) +0.178, [0.067, 0.311]. With 45 questions these intervals are wide, but
neither includes zero.

## Demo

![The Gradio app answering a return question with the LoRA adapter](docs/demo_answer.jpg)

The app (`python -m app.gradio_app --adapter PATH --share`) answers with a verdict badge, conditions, exceptions and cited
chunks, shows the retrieved chunks with their similarity to the question, and flags claims that the cited text does not support.
A switch in the question box turns the LoRA adapter on or off (off runs the same weights as the base model), example questions run
with one click, and a collapsed settings panel holds the retrieval mode (dense, BM25 or hybrid), k, the refusal threshold tau, the
repair retry and claim verification. Out-of-scope questions are refused either before the model runs (best cosine below tau) or by
the model itself. The screenshot is a real run on Colab with the trained adapter.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> R[Retrieve: bge-small dense + BM25, fused with RRF, top-k]
    R --> G{Best cosine >= tau?}
    G -- no --> F[Fallback: InsufficientEvidence, model not called]
    G -- yes --> P[Prompt: context-only rules, chunks with ids]
    P --> M[Qwen2.5-1.5B-Instruct, optional LoRA adapter]
    M --> V[Parse JSON, validate schema, drop invented chunk ids]
    V --> N[Claim check: NLI against cited chunks]
    N --> A[Verdict, conditions, exceptions, citations]
```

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

## Phase 2: RAG with guardrails

The pipeline is built, tested, and evaluated for the **base model** (no fine-tuning) on a hand-verified
benchmark. Phase 3 will add the LoRA adapter and compare against these numbers. Every figure below comes from a
file in `results/phase2/`.

**Corpus.** 29 consumer policy documents (returns, refunds, warranties, terms of service, privacy) from
Pakistani and global companies, listed in `phase2_rag/corpus/sources.csv`. Five of the 34 candidate sources are
excluded and recorded with a `status`: four could not be obtained, and one fetch (Dell) returned the shop home
page instead of the warranty terms. Raw documents are not redistributed. Ingestion produced 1,123 sections and
about 201,400 words (`results/phase2/parse_quality.json`, which also lists what page chrome was dropped per
document). Most PDFs here are browser prints of web pages, so their page number is 1 and `section_id` is the
reliable citation anchor.

**Pipeline** (`phase2_rag/`):

1. `ingest.py` turns HTML, PDF and text into sections (heading plus text) with stable ids `<doc_id>/<clause or heading slug>`.
   It strips menus, cookie text, footers and any personal data a signed-in browser put into a saved page.
2. `chunk.py` builds three chunking strategies for the ablation: fixed 256 tokens (overlap 32), fixed 512 (overlap 64),
   and structure-aware (a chunk per section, token windows only inside long sections, tiny sections merged). Chunk ids
   look like `daraz-returns_Chunk4`. Every chunk keeps its section id(s), path, page, company and policy type.
3. `index.py` embeds chunks with `BAAI/bge-small-en-v1.5` (L2-normalised, FAISS exact inner product) and builds a BM25 index.
4. `retrieve.py` offers dense, BM25 and hybrid retrieval. Hybrid is reciprocal rank fusion of the two rankings.
5. `generate.py` and `prompts.py` build a context-only prompt (each excerpt prefixed with its chunk id and metadata) and
   generate greedily with `Qwen/Qwen2.5-1.5B-Instruct`. The same prompt file is shared with Phase 3.
6. `guardrails.py` has two refusal levels. If the best cosine similarity between the question and any chunk is below a
   threshold tau, it returns a fixed "insufficient evidence" object without calling the model; tau is tuned on the dev set
   only. The model may also refuse itself. Outputs are parsed and schema-validated, and cited chunk ids that were not
   retrieved are counted and stripped. Evaluation uses no repair retries, so JSON validity is reported as the model behaves.

**Answer format** (`schema.py`): `eligibility` (Yes, No, Conditional, NotApplicable or InsufficientEvidence), `answer`,
`conditions`, `exceptions` and `citations`, with inline citations such as `[daraz-returns_Chunk4]`.

**Benchmark and metrics** (`evaluate.py`). A 45-question test set (25 eligibility, 10 informational, 10 should-refuse,
including 7 exception-clause and 3 cross-company questions) and a separate 15-question dev set. Gold labels are at the
section level, so changing the chunking never invalidates them. Questions were drafted by a teacher model from corpus
sections, screened by a second model family, and then **verified and corrected by hand**
(`phase2_rag/benchmark/review.csv` records every correction and why); the evaluation refuses unverified rows. Before the
run, `check_corpus.py` confirmed that all 45 answerable questions' gold sections in the evaluated corpus match the text the
author verified (`results/phase2/corpus_check.json`); an earlier mismatch (a regional variant of one page) was found and
fixed that way.

### Retrieval ablation (35 answerable test questions, section-level)

| Chunking | Mode | MRR | R@1 | R@3 | R@5 | R@8 |
|---|---|---|---|---|---|---|
| fixed 256 | dense | 0.623 | 0.514 | 0.743 | 0.743 | 0.757 |
| fixed 256 | BM25 | 0.422 | 0.343 | 0.486 | 0.543 | 0.600 |
| fixed 256 | hybrid | 0.578 | 0.514 | 0.629 | 0.686 | 0.714 |
| fixed 512 | dense | 0.440 | 0.329 | 0.557 | 0.586 | 0.586 |
| fixed 512 | BM25 | 0.374 | 0.286 | 0.443 | 0.529 | 0.557 |
| fixed 512 | hybrid | 0.495 | 0.414 | 0.557 | 0.557 | 0.586 |
| **structure-aware** | **dense** | **0.655** | **0.543** | **0.743** | **0.829** | **0.871** |
| structure-aware | BM25 | 0.491 | 0.371 | 0.571 | 0.629 | 0.771 |
| structure-aware | hybrid | 0.622 | 0.514 | 0.686 | 0.771 | 0.857 |

Structure-aware chunking is best in every mode and 512-token chunks are worst. Dense retrieval beat hybrid here, and
BM25 alone was weakest; the dense-vs-hybrid gap (0.03 MRR) is small for 35 questions and no confidence interval was
computed, so it should not be read as a firm ranking. Source: `results/phase2/retrieval_ablation_test.md`.

### Refusal threshold (tuned on the dev set only)

The retrieval gate refuses without calling the model when the best cosine similarity is below tau. On the 15 dev
questions the sweep chose **tau = 0.68**: refusal precision 1.00 and recall 0.80, with 0 of 10 answerable dev questions
wrongly refused (`results/phase2/tau_sweep_dev.png`). The margin is thin: one answerable dev question scores 0.686. On the test
set the gate refused 8 questions, 6 of them should-refuse and 2 answerable ones wrongly.

### Base model + RAG (Qwen2.5-1.5B-Instruct, structure-aware chunks, hybrid retrieval, k=4, tau=0.68, no repair)

| Metric | Value |
|---|---|
| JSON validity (37 model calls) | 1.000 |
| Schema compliance | 0.757 |
| Eligibility accuracy, all 45 questions | 0.267 |
| Eligibility accuracy, the 25 eligibility questions | 0.160 |
| Citation precision / recall | 0.517 / 0.650 |
| Invented-id rate (strict) | 0.324 |
| Correct-refusal rate (10 should-refuse questions) | 0.800 |
| False-refusal rate (35 answerable questions) | 0.429 |
| Faithfulness (judge, 32 answers scored) | 0.594 |
| Exception recall (judge, 11 questions scored) | 0.091 |
| ROUGE-L vs gold answer (33 answers) | 0.265 |
| Mean latency per question | 2.3 s |

Faithfulness and exception recall were scored by `gemini-3.5-flash-lite`, a small judge chosen because larger Gemini models
were overloaded or out of free-tier quota during the run; a stronger judge could score differently. Source:
`results/phase2/base_test_metrics.json`.

### Why the base model scores this way (`results/phase2/base_test_error_analysis.md`)

- **It collapses to two behaviours.** On answerable questions it only ever answers Yes (20 times) or refuses (15 times);
  it never says No, Conditional or NotApplicable. Of its 20 verdicts, 4 are correct, and it labels none of the 10
  informational questions NotApplicable.
- **Most false refusals are the model's own, and often with the evidence in front of it.** Of 15 false refusals, 13 are the
  model's and 2 come from the gate. In 9 of the 15 the gold section was in the context it saw. Retrieval put the gold section in the top 4 for 26 of
  the 35 answerable questions.
- **The invented-citation rate is mostly a formatting artifact.** 12 of 37 cited ids fail strict matching, but 10 of those
  exist once the square brackets the model copied from the prompt are removed; the real invented-id rate is 2 of 37 (5.4%).
  All 9 schema failures are this same bracket problem, and each such answer is replaced by the fixed fallback.
- **The retrieval gate cannot catch in-domain questions that the corpus does not cover.** The four should-refuse questions that
  passed the gate score 0.70 to 0.73 similarity; the model refused two and answered "Yes" to "Can I pay for a Daraz order
  with Bitcoin?" and one other.

### Limitations (Phase 2)

- The benchmark is small (45 test, 15 dev) and drafted by language models before hand verification; one test question
  (t-004, a "Verizon phone") never names the company whose policy answers it. Differences between retrieval modes of a few
  hundredths are within noise.
- tau was tuned on 15 dev questions with a thin margin and did not transfer perfectly: it wrongly refused 2 answerable test
  questions.
- The judge is a small model; judged metrics cover 32 and 11 questions, not all 45.
- The corpus is 29 documents. Four planned sources could not be obtained, and several PDFs are browser prints with one page,
  so `section_id`, not page number, is the citation anchor.
- Retrieval metrics count a chunk through its primary section; the more lenient "any overlapped section" mapping is
  implemented but was not run.

## Phase 3: QLoRA fine-tuning

The Phase 2 error analysis showed three base-model failures: it only ever answered Yes or refused, it refused with the evidence in
its context, and it copied the square brackets of `[chunk_id]` into its citations. The adapter is trained on the same prompt
(`phase2_rag/prompts.py`) with targets that show the right verdict, the citation format and the exception clauses.

**Dataset** (`phase3_peft/build_dataset.py`): 424 examples after validation, 381 train and 43 validation (40 after the check below).
Each example is a real inference-time prompt: the system prompt, four excerpts from the Phase 2 retriever (the gold excerpt forced in,
position shuffled) and the question; a teacher model wrote the question and the target answer from the gold excerpt(s).

| Category | Examples |
|---|---|
| Eligibility (Yes 70, No 75, Conditional 56) | 201 |
| Informational (NotApplicable) | 91 |
| Insufficient evidence | 90 |
| Hard negative (a near-miss policy of another company in the context) | 35 |
| Multi-excerpt with an exception | 7 |

The planned mix had more multi-excerpt (10%) and hard-negative (15%) examples; the corpus did not have enough suitable source chunks.
Teachers were a mix of `gpt-oss-120b`, `gpt-oss-20b` (Groq) and `gemini-3.5-flash-lite`, recorded per example; free-tier daily
quotas forced this. Source chunks of the benchmark's gold sections were never used, and questions with cosine similarity above 0.85 to a
benchmark question were dropped (drop counts by reason: `results/phase3/dataset_stats.json`).

**Validation of the targets.** Schema validity, the right verdict, only given chunk ids cited, a citation on every condition and
exception (added automatically when the example has a single source excerpt, 70 cases), the company named in the question, and
placeholder entries such as "None" removed. Claim support is checked by a local NLI cross-encoder
(`phase2_rag/verify_claims.py`, `cross-encoder/nli-deberta-v3-base`), each claim against the best two-sentence window of the chunk
it cites; it checks the conditions and exceptions strictly and the free-form answer sentence only when there is nothing else to check,
because NLI scores such sentences as neutral even when they are right. For insufficient-evidence examples, a language model checks that
the retrieved excerpts really do not answer the question (26 examples removed). This last check was added after the first review
found 5 of 9 sampled insufficient-evidence examples were answerable from their own context.

**Validation split.** The 43 validation rows were checked against their source excerpts by the project assistant at the author's request:
34 confirmed, 6 corrected (four overclaimed verdicts changed to Conditional, one condition removed, one answer rewritten), 3 dropped,
leaving 40. The decisions and reasons are in `val_review_verified.csv` (Drive). This is not an independent hand check by the author,
and the 381 training examples were not reviewed row by row.

**Training** (`phase3_peft/train_qlora.py`): 4-bit NF4 with double quantization, fp16 compute (a T4 has no bf16), LoRA r=16, alpha=32,
dropout 0.05 on the `q,k,v,o,gate,up,down` projections (18.46M trainable parameters, 1.18% of 1.56B), learning rate 2e-4 with cosine decay
and 3% warmup, 3 epochs, effective batch 16, gradient checkpointing, loss on the assistant tokens only. It is an explicit training loop
(token-weighted gradient accumulation, exact resume). Result (`results/phase3/r16_a32/`): 72 steps, 2,151 s on a T4, peak GPU memory
6.3 GB, validation loss 0.654 before training, 0.377 after epoch 1, 0.361 after epochs 2 and 3. The validation loss is flat after the
second epoch while the training loss keeps falling, so the best checkpoint is from epoch 2.

![QLoRA loss curves](results/phase3/r16_a32/loss_curve.png)

**What the ablation shows** (`results/phase3/*_error_analysis.md`; per-question: `ablation_r16_a32_test_per_question.csv`):
- The verdict collapse is largely fixed: the base model used only Yes and refusals; the adapter uses all five verdicts (Yes 14, No 8,
  Conditional 7, refusals 3, NotApplicable 3 on answerable questions). 12 of its 32 given verdicts are correct, against 4 of 20 for the base.
- Refusals: all 10 should-refuse questions are refused (base 8), and false refusals fell from 15 to 3 of 35. The four in-domain
  unanswerable questions that passed the retrieval gate were all refused by the model; the base answered Yes to two of them.
- Citations: the bracket-copying error is gone (strict invented-id rate 32.4% to 3.4%; schema failures 9 to 1). Citation precision rose
  but citation recall fell slightly (0.650 to 0.594): the adapter cites fewer chunks.
- Exceptions and faithfulness: judged exception recall rises from 0.091 to 0.361 and faithfulness from 0.594 to 0.790, the clearest
  gain after refusals, though on small judged samples.
- Still weak: informational questions are labelled NotApplicable only 3 of 10 times (base 0), and Conditional questions are mostly
  mislabelled. Overall eligibility accuracy is 0.489, well below a usable level.

**Limitations (Phase 3).** The training data is teacher-written and only partly checked; label noise on verdicts (about 4 of 20 sampled
eligibility rows needed a different verdict) probably limits the Yes/No/Conditional gains. Latency rose from 2.5 s to 6.7 s per
question: the adapter is run unmerged and the answers are longer. The judge-scored exception recall and faithfulness come from a small
judge (`gemini-3.5-flash-lite`) and cover only the 11 to 12 questions with gold exceptions and the 32 to 33 answers each condition
produced, so the two conditions are scored on slightly different sets; treat the gaps as indicative. The 45-question benchmark gives wide confidence intervals, only one
adapter configuration (r=16) was trained, and the r=8 ablation was not run.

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
phase2_rag/             corpus list, fetch, ingest, chunk, index, retrieve, prompts, guardrails, generate, evaluate, benchmark
notebooks/              thin Colab drivers
results/phase1/         metrics, plots, sanity checks, tables
```

## References and acknowledgements

- Attention and Pre-LN transformer patterns informed by Rush et al., *The Annotated Transformer* (Harvard NLP), and Karpathy's *minGPT*.
- Denoising pretraining follows the idea of Lewis et al., *BART* (2020), implemented from scratch here.
- Datasets: LexGLUE (Chalkidis et al., 2022; CC BY 4.0) including UNFAIR-ToS (Lippi et al., 2019) and LEDGAR (Tuggener et al., 2020); Plain English Summarization of Contracts (Manor and Li, 2019).
- Raw policy documents are not redistributed; `phase2_rag/corpus/sources.csv` lists their sources.

## Author

Akram Khan (2023370) and Muhammad Sufyan (2023523), GIK Institute of Engineering Sciences and Technology, DS-462.
