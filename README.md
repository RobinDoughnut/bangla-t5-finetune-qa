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

> **Finding:** eval loss looks deceptively good (0.37) because the teacher-forced loss is easy to minimize on short target sequences, but at actual generation time T5-base almost never produces valid Bangla text — predictions are overwhelmingly empty or whitespace-only. Its English-pretrained SentencePiece vocabulary has essentially no meaningful coverage of Bangla script. This is the central result of the 3-way comparison: a Bangla-aware tokenizer/pretraining (see [bangla-qa-banglat5](https://github.com/RobinDoughnut/bangla-qa-banglat5)) isn't a marginal improvement here, it's a hard requirement.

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
