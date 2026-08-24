# Bangla QA with T5-base

Fine-tuning [`t5-base`](https://huggingface.co/t5-base) for extractive question answering on the Bangla SQuAD dataset ([csebuetnlp/squad_bn](https://huggingface.co/datasets/csebuetnlp/squad_bn)). Evaluated using Exact Match (EM) and F1 score.

## Related Experiments

Part of a 4-way comparison of QA architectures on Bangla SQuAD:

| Repo | Model | Architecture |
|------|-------|--------------|
| [bangla-qa-banglat5](https://github.com/RobinDoughnut/bangla-qa-banglat5) | BanglaT5 | Encoder-Decoder, Bangla-pretrained |
| [bangla-qa-mt5](https://github.com/RobinDoughnut/bangla-qa-mt5) | mT5-base | Encoder-Decoder, multilingual-pretrained |
| **bangla-t5-finetune-qa** (this repo) | T5-base | Encoder-Decoder, English-pretrained |
| [mbert-finetune-banglaSQUAD](https://github.com/RobinDoughnut/mbert-finetune-banglaSQUAD) | mBERT | Encoder-only, span extraction |

## Approach

T5-base is a seq2seq model that generates the answer as text given the question and context, using the same input format as BanglaT5.

| | BanglaT5 | T5-base |
|---|---|---|
| Pretrained on | Bangla corpus | English C4 |
| Architecture | Encoder-Decoder | Encoder-Decoder |
| Parameters | 247,577,856 | 222,903,552 |
| Output | Generated answer text | Generated answer text |
| Input format | `"question: Q context: C"` | `"question: Q context: C"` |

## Dataset

| Split | Examples |
|-------|----------|
| Train | 68,674 |
| Validation | 1,251 |
| Test | 1,252 |

(Unanswerable questions are excluded.)

## Data Preprocessing & Text Representation

Documented here for citation purposes.

**Preprocessing pipeline** (`src/prepare_data.py`, `src/train.py:load_squad_json`):

1. **Source**: `csebuetnlp/squad_bn` (Bangla SQuAD), loaded via the HuggingFace `datasets` library.
2. **Re-grouping**: the raw dataset is flat (one row per question-context pair, with the context
   string repeated for every question that shares it). Rows are re-grouped into SQuAD's canonical
   `{title: [{context, qas: [...]}]}` nested structure so each unique context appears once.
3. **Unanswerable-question filtering**: rows with an empty `answers` list are dropped. This is what
   shrinks the raw split sizes -- 118,117 / 2,502 / 2,504 train/validation/test in the current
   dataset snapshot -- down to 68,674 / 1,251 / 1,252, the sizes reported under Dataset above.
4. **Target answer selection**: `squad_bn` provides multiple human-annotated gold answer spans for
   some questions. Training uses only the first (`answers.text[0]`) as the target sequence `y`; at
   evaluation time all gold answers are retained, and EM/F1/BERTScore are computed against every
   gold answer with the maximum taken per example (standard SQuAD protocol).
5. **Prompt construction** (text-to-text framing, no task-specific output head):
   `"question: {question} context: {context}"` -> target: answer text.
6. **No text normalization** (lowercasing, punctuation stripping, diacritic folding) is applied
   before tokenization -- raw Bangla UTF-8 text is passed directly into the model's subword
   tokenizer.
7. **Truncation/padding**: input sequences truncated to 512 subword tokens, targets to 64; batches
   are dynamically padded per-batch (`DataCollatorForSeq2Seq`), and label padding positions are
   masked with `-100` so they don't contribute to the cross-entropy loss.

**Text embedding**:

- Tokenizer: SentencePiece unigram-model subword tokenizer (`T5Tokenizer`), same mechanism as
  BanglaT5, but the vocabulary itself was trained on **English-only C4**, not Bangla text.
- Vocabulary: 32,128 subword tokens (English C4 corpus).
- Embedding dimension (`d_model`): 768, across 12 encoder + 12 decoder layers.
- A single learned embedding matrix (`vocab_size x d_model`) maps token ids to dense vectors,
  **tied** (`tie_word_embeddings=True`) across the encoder input embedding, decoder input
  embedding, and output (LM head) projection.
- Positional information is **not** injected via absolute/sinusoidal embeddings; T5-family models
  add a learned **relative position bias** to the attention logits at every layer instead
  (`relative_attention_num_buckets=32`, `relative_attention_max_distance=128`).
- **This vocabulary is the load-bearing variable in this repo's result.** Because it was never
  exposed to Bangla script, essentially every Bangla token falls outside the embedding matrix's
  meaningful coverage and maps to `<unk>` (see Results/Limitations below) -- the EM/F1 = 0.00
  outcome is a direct, mechanical consequence of subword vocabulary coverage, not of the seq2seq
  architecture or the fine-tuning procedure, both of which are identical to BanglaT5's.

## Requirements

- Python 3.10+
- CUDA-capable GPU recommended

## Setup

```bash
git clone <repo-url>
cd bangla-qa-t5

python3 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

## Data

```bash
python src/prepare_data.py
```

Downloads `csebuetnlp/squad_bn` and saves splits under `data/squad_bn/`.

## Training

```bash
python src/train.py
```

Saves the best checkpoint to `outputs/model/best/`. Model stats and per-epoch timing are printed to stdout.

**Key hyperparameters:**

| Parameter | Value |
|-----------|-------|
| Base model | `t5-base` |
| Max input length | 512 tokens |
| Max target length | 64 tokens |
| Batch size (per device) | 4 |
| Gradient accumulation steps | 4 (effective batch = 16) |
| Epochs | 3 |
| Learning rate | 3e-5 |
| Weight decay | 0.01 |
| Warmup ratio | 0.1 |
| Optimizer | Adafactor |
| Mixed precision | bf16 (if supported) |
| Gradient checkpointing | Yes |

## Evaluation

```bash
python src/evaluate_model.py
```

Generates predictions with beam search (4 beams) and reports EM, F1, and BERTScore-F1 on validation and test splits.

## Results

**Model stats:**

| Metric | Value |
|--------|-------|
| Trainable parameters | 222,903,552 |
| Total parameters | 222,903,552 |
| Model size (fp32) | 850.3 MB |

**Training** (RTX 4070, effective batch size 16):

| Epoch | Eval loss | Time |
|-------|-----------|------|
| 1 | 0.3681 | 33.3 min |
| 2 | 0.3661 | 33.3 min |
| 3 | 0.3655 | 33.3 min |

**Evaluation** (BERTScore-F1 uses `bert-base-multilingual-cased`, unrescaled, max over gold references):

| Split | EM | F1 | BERTScore-F1 | N |
|-------|-----|-----|--------------|-------|
| Validation | 0.00 | 0.00 | 1.59 | 1,251 |
| Test | 0.00 | 0.00 | 1.65 | 1,252 |

> **Finding:** eval loss looks deceptively good (0.37) because the teacher-forced loss is easy to minimize on short target sequences, but at actual generation time T5-base almost never produces valid Bangla text — predictions are overwhelmingly empty or whitespace-only. Its English-pretrained SentencePiece vocabulary has essentially no meaningful coverage of Bangla script: every Bangla word tokenizes to `<unk>`, so `skip_special_tokens=True` decodes to the empty string.
>
> **Bangla-script coverage in the vocabulary is a hard requirement.** [mT5-base](https://github.com/RobinDoughnut/bangla-qa-mt5) isolates this cleanly — same architecture, input format, data, and trainer, differing only in vocabulary — and moves the score from EM 0.00 to EM 38.10 on test.
>
> **Beyond that threshold, the differences are modest.** Once a model can represent Bangla at all, the remaining spread across pretraining strategies is far smaller than the gap to zero:
>
> | Model | Test EM | Test F1 | BERTScore-F1 | Params |
> |-------|---------|---------|--------------|--------|
> | [BanglaT5](https://github.com/RobinDoughnut/bangla-qa-banglat5) | 53.19 | 67.90 | 91.10 | 248M |
> | [mBERT](https://github.com/RobinDoughnut/mbert-finetune-banglaSQUAD) | 52.24 | 65.87 | 90.18 | 178M |
> | [mT5-base](https://github.com/RobinDoughnut/bangla-qa-mt5) | 38.10 | 54.22 | 86.76 | 582M |
> | T5-base (this repo) | 0.00 | 0.00 | 1.65 | 223M |
>
> Bangla-specific pretraining (BanglaT5) leads, but general multilingual mBERT is within 0.95 EM of it using the fewest parameters of any model here — so dedicated pretraining is an incremental gain, not a categorical one. mT5-base is the outlier: largest model, third place. Its eval loss was still falling at epoch 3, so it is plausibly under-trained at 3 epochs rather than inherently weaker, and that result should be treated as provisional.

## Limitations

The comparison table above rests on single runs, and two caveats bound how strongly it can be read.

**No variance estimate.** Each number comes from one training run at one seed, and none of these repos measure seed-to-seed variation. The BanglaT5 (53.19 EM) vs mBERT (52.24 EM) gap is 0.95 points on 1,252 test examples — about 12 questions — and should not be treated as a reliable ordering between those two. The gap from either leader down to mT5-base (38.10 EM) is large enough to survive that objection, and the gap to T5-base (0.00) is categorical.

**Fixed 3-epoch budget across all models.** This holds the training protocol constant, which is what makes the tokenizer comparison clean, but it does not show any model at its own optimum. mBERT was already overfitting by epoch 3 (eval loss 1.359 → 1.503) while mT5's was still falling — so the budget arguably flatters mBERT and penalises mT5. These are not "best achievable" numbers for any model.

**Dataset caveat.** In `csebuetnlp/squad_bn`, 13.3% of validation and 13.6% of test rows carry an `answer_start` that is 1–5 characters too large. The gold text itself is intact and the train split is clean (0/78,328), so neither training nor the text-based EM/F1/BERTScore metrics reported here are affected — but anyone scoring predictions against character offsets rather than text would be. See the [mT5 repo](https://github.com/RobinDoughnut/bangla-qa-mt5#limitations) for the full breakdown.

## Project Structure

```
bangla-qa-t5/
├── data/
│   └── squad_bn/          # gitignored — run prepare_data.py to populate
├── outputs/
│   └── model/             # gitignored — created during training
│       ├── best/
│       └── checkpoints/
├── src/
│   ├── prepare_data.py    # downloads dataset from HuggingFace
│   ├── train.py           # seq2seq fine-tuning script
│   └── evaluate_model.py  # generation + EM / F1 evaluation
├── requirements.txt
└── README.md
```

## Reproducing Results

```bash
git clone <repo-url> && cd bangla-qa-t5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/prepare_data.py
python src/train.py
python src/evaluate_model.py
```
