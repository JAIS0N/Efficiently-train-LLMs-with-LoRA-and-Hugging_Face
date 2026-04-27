# 🚀 Efficient LLM Fine-Tuning with LoRA and Hugging Face

> Fine-tune **FLAN-T5-XXL** (11B parameters) on a **single GPU** using Low-Rank Adaptation (LoRA) and 8-bit quantization — achieving better performance than full fine-tuning at a fraction of the cost.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Why LoRA?](#why-lora)
- [Results](#results)
- [Requirements](#requirements)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Pipeline Walkthrough](#pipeline-walkthrough)
  - [1. Dataset](#1-dataset)
  - [2. Preprocessing](#2-preprocessing)
  - [3. Model Loading with int-8 Quantization](#3-model-loading-with-int-8-quantization)
  - [4. LoRA Configuration](#4-lora-configuration)
  - [5. Training](#5-training)
  - [6. Inference](#6-inference)
  - [7. Evaluation](#7-evaluation)
- [Key Concepts](#key-concepts)
- [Hyperparameters](#hyperparameters)
- [Benchmarks](#benchmarks)
- [Limitations](#limitations)
- [References](#references)

---

## Overview

This project demonstrates **parameter-efficient fine-tuning (PEFT)** of a large language model for the task of **abstractive text summarization**. Instead of updating all 11 billion parameters (which would require multiple high-end GPUs), we use:

- **LoRA (Low-Rank Adaptation)** — injects small trainable matrices into frozen attention layers
- **bitsandbytes int-8 quantization** — reduces model memory footprint by ~4×
- **Hugging Face PEFT + Transformers** — production-ready tooling for the full pipeline

The model is trained on the [SAMSum](https://huggingface.co/datasets/samsum) dataset — a collection of ~16,000 messenger-style conversations with human-written summaries.

---

## Why LoRA?

Training a full LLM like FLAN-T5-XXL requires updating **11 billion parameters**, which is:

- 💸 Expensive (requires 8× A100 40GB GPUs, ~$322 per run)
- 🐢 Slow
- 🧠 Memory-intensive (model alone is 40+ GB)

**LoRA** solves this by freezing all original weights and inserting two small low-rank matrices (A and B) into the attention layers:

```
W_updated = W_frozen + (A × B)
```

Where rank `r << d`, meaning only a tiny fraction of parameters are ever trained.

| | Full Fine-Tuning | LoRA Fine-Tuning |
|---|---|---|
| Parameters trained | 11,154,206,720 | **18,874,368** |
| % of model | 100% | **0.169%** |
| Checkpoint size | ~40 GB | **84 MB** |
| Hardware needed | 8× A100 40GB | **1× GPU** |

---

## Results

Evaluated using **ROUGE** (Recall-Oriented Understudy for Gisting Evaluation) on the SAMSum test set (819 samples):

| Metric | Score |
|---|---|
| **ROUGE-1** | **50.39%** |
| **ROUGE-2** | **24.84%** |
| **ROUGE-L** | **41.37%** |
| **ROUGE-Lsum** | **41.39%** |

> 📌 For comparison, a **full fine-tune of FLAN-T5-Base** (much smaller model) achieves ROUGE-1 of **47.23%**.  
> Our LoRA approach on XXL **outperforms** it by ~3% while being dramatically cheaper to train.

---

## Requirements

### Hardware

- Minimum: **1× GPU with 18GB+ VRAM** (for inference)
- Recommended: **1× A100 40GB or equivalent** (for training)
- Tested on: AWS PyTorch Deep Learning AMI with CUDA pre-installed

### Software

- Python 3.8+
- PyTorch (with CUDA)
- CUDA drivers (pre-installed on AWS DLAMI)

---

## Installation

```bash
# Install Hugging Face + PEFT ecosystem
pip install "peft==0.2.0"
pip install "transformers==4.27.2" \
            "datasets==2.9.0" \
            "accelerate==0.17.1" \
            "evaluate==0.4.0" \
            "bitsandbytes==0.37.1" \
            loralib --upgrade --quiet

# Install additional training and evaluation utilities
pip install rouge-score tensorboard py7zr
```

---

## Project Structure

```
.
├── notebook.ipynb               # Main training notebook
├── data/
│   ├── train/                   # Preprocessed training set (saved to disk)
│   └── eval/                    # Preprocessed evaluation set (saved to disk)
├── results/                     # Saved LoRA adapter weights (~84MB)
│   ├── adapter_config.json
│   └── adapter_model.bin
└── lora-flan-t5-xxl/
    └── logs/                    # TensorBoard training logs
```

---

## Pipeline Walkthrough

### 1. Dataset

We use the **SAMSum** dataset from Hugging Face Hub.

```python
from datasets import load_dataset

dataset = load_dataset("samsum")
# Train dataset size: 14,732
# Test dataset size:    819
```

Each sample contains a `dialogue` (input) and a `summary` (target label):

```json
{
  "id": "13818513",
  "dialogue": "Amanda: I baked cookies. Do you want some?\nJerry: Sure!\nAmanda: I'll bring you tomorrow :-)",
  "summary": "Amanda baked cookies and will bring Jerry some tomorrow."
}
```

---

### 2. Preprocessing

#### Determine optimal sequence lengths

Rather than padding everything to the absolute maximum, we use **percentile-based** length cutoffs for efficiency:

```python
# 85th percentile of input lengths
max_source_length = int(np.percentile(input_lengths, 85))

# 90th percentile of target lengths
max_target_length = int(np.percentile(target_lengths, 90))
```

#### Tokenize and format

T5-family models require a **task prefix** to understand what to do:

```python
def preprocess_function(sample, padding="max_length"):
    # Add instruction prefix — required for T5
    inputs = ["summarize: " + item for item in sample["dialogue"]]

    model_inputs = tokenizer(inputs, max_length=max_source_length,
                             padding=padding, truncation=True)

    labels = tokenizer(text_target=sample["summary"],
                       max_length=max_target_length,
                       padding=padding, truncation=True)

    # Mask padding tokens in labels with -100 so loss ignores them
    labels["input_ids"] = [
        [(l if l != tokenizer.pad_token_id else -100) for l in label]
        for label in labels["input_ids"]
    ]

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

# Apply and save to disk
tokenized_dataset = dataset.map(preprocess_function, batched=True,
                                remove_columns=["dialogue", "summary", "id"])
tokenized_dataset["train"].save_to_disk("data/train")
tokenized_dataset["test"].save_to_disk("data/eval")
```

> ⚠️ Label tokens set to `-100` are ignored by PyTorch's `CrossEntropyLoss` — this prevents the model from being penalized for "predicting" padding.

---

### 3. Model Loading with int-8 Quantization

We use a **sharded** version of FLAN-T5-XXL to load the model shard-by-shard without running out of memory:

```python
from transformers import AutoModelForSeq2SeqLM

model_id = "philschmid/flan-t5-xxl-sharded-fp16"

model = AutoModelForSeq2SeqLM.from_pretrained(
    model_id,
    load_in_8bit=True,   # Quantize weights to int-8 via bitsandbytes (~4x memory reduction)
    device_map="auto"    # Automatically distribute across available GPUs
)
```

**Why int-8?**  
bitsandbytes LLM.int8() quantizes the model's frozen weights from float16 → int8 without significant accuracy loss. This alone reduces memory from ~40GB to ~10GB.

---

### 4. LoRA Configuration

```python
from peft import LoraConfig, get_peft_model, prepare_model_for_int8_training, TaskType

lora_config = LoraConfig(
    r=16,                          # Rank — controls adapter size vs. expressiveness
    lora_alpha=32,                 # Scaling factor (effective scale = alpha / r = 2.0)
    target_modules=["q", "v"],     # Apply LoRA only to query & value attention projections
    lora_dropout=0.05,             # Dropout for regularization
    bias="none",                   # Don't train bias terms
    task_type=TaskType.SEQ_2_SEQ_LM
)

# Step 1: Prepare the int-8 model for training (casts certain layers back to float for stability)
model = prepare_model_for_int8_training(model)

# Step 2: Inject LoRA adapters into the model
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# trainable params: 18,874,368 || all params: 11,154,206,720 || trainable%: 0.169%
```

**LoRA parameter guide:**

| Parameter | Value | Effect |
|---|---|---|
| `r` | 16 | Rank of adapter matrices. Higher = more capacity, more memory |
| `lora_alpha` | 32 | Scale factor. Effective scale = alpha/r |
| `target_modules` | `["q", "v"]` | Which attention projections to adapt |
| `lora_dropout` | 0.05 | Regularization to prevent overfitting |

---

### 5. Training

```python
from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments

# Data collator handles dynamic padding within batches
data_collator = DataCollatorForSeq2Seq(
    tokenizer,
    model=model,
    label_pad_token_id=-100,
    pad_to_multiple_of=8        # Padding to multiples of 8 is faster on Tensor Cores
)

training_args = Seq2SeqTrainingArguments(
    output_dir="lora-flan-t5-xxl",
    auto_find_batch_size=True,  # Finds largest batch that fits in VRAM
    learning_rate=1e-3,         # Higher LR works well for LoRA (only adapters train)
    num_train_epochs=5,
    logging_steps=500,
    save_strategy="no",
    report_to="tensorboard",
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=tokenized_dataset["train"],
)

model.config.use_cache = False  # Disable KV cache during training (not needed)
trainer.train()

# Save only the LoRA adapter weights (~84MB)
trainer.model.save_pretrained("results")
tokenizer.save_pretrained("results")
```

---

### 6. Inference

```python
from peft import PeftModel, PeftConfig

# Load config to find the base model name
config = PeftConfig.from_pretrained("results")

# Load base model + LoRA adapters
model = AutoModelForSeq2SeqLM.from_pretrained(
    config.base_model_name_or_path,
    load_in_8bit=True,
    device_map={"": 0}
)
model = PeftModel.from_pretrained(model, "results", device_map={"": 0})
model.eval()

# Run inference on a sample
input_ids = tokenizer(sample["dialogue"], return_tensors="pt", truncation=True).input_ids.cuda()
outputs = model.generate(input_ids=input_ids, max_new_tokens=50, do_sample=True, top_p=0.9)

print(tokenizer.batch_decode(outputs.detach().cpu().numpy(), skip_special_tokens=True)[0])
```

---

### 7. Evaluation

```python
import evaluate
from tqdm import tqdm

metric = evaluate.load("rouge")

def evaluate_peft_model(sample, max_target_length=50):
    outputs = model.generate(
        input_ids=sample["input_ids"].unsqueeze(0).cuda(),
        do_sample=True, top_p=0.9, max_new_tokens=max_target_length
    )
    prediction = tokenizer.decode(outputs[0].detach().cpu().numpy(), skip_special_tokens=True)
    labels = np.where(sample['labels'] != -100, sample['labels'], tokenizer.pad_token_id)
    labels = tokenizer.decode(labels, skip_special_tokens=True)
    return prediction, labels

test_dataset = load_from_disk("data/eval/").with_format("torch")

predictions, references = [], []
for sample in tqdm(test_dataset):       # ~45 minutes on a single GPU
    p, l = evaluate_peft_model(sample)
    predictions.append(p)
    references.append(l)

rogue = metric.compute(predictions=predictions, references=references, use_stemmer=True)
print(f"ROUGE-1:    {rogue['rouge1'] * 100:.2f}%")   # 50.39%
print(f"ROUGE-2:    {rogue['rouge2'] * 100:.2f}%")   # 24.84%
print(f"ROUGE-L:    {rogue['rougeL'] * 100:.2f}%")   # 41.37%
```

---

## Key Concepts

### Low-Rank Adaptation (LoRA)

LoRA decomposes weight updates into two small matrices:

```
ΔW = A × B
where A ∈ ℝ^(d×r), B ∈ ℝ^(r×d), and r << d
```

Only A and B are trained. The original weight W is frozen. At inference, `W + AB` can optionally be merged into a single matrix with zero added latency.

### int-8 Quantization

The `bitsandbytes` library uses **LLM.int8()** — a mixed-precision scheme that quantizes most weights to int8 while keeping outlier features in float16. This gives ~4× memory savings with minimal accuracy degradation.

### KV Caching

During **autoregressive generation**, the model computes Key (K) and Value (V) matrices for each token. KV caching stores these so they don't have to be recomputed at every step — dramatically speeding up inference. It is **disabled during training** since the full sequence is always available in a single forward pass.

### ROUGE Score

ROUGE measures n-gram overlap between generated and reference summaries:
- **ROUGE-1** — unigram overlap
- **ROUGE-2** — bigram overlap
- **ROUGE-L** — longest common subsequence

---

## Hyperparameters

| Hyperparameter | Value | Notes |
|---|---|---|
| Base model | `flan-t5-xxl` | 11B parameter encoder-decoder |
| LoRA rank (`r`) | 16 | Adapter expressiveness |
| LoRA alpha | 32 | Effective scale = 2.0 |
| LoRA target modules | `["q", "v"]` | Query and value projections |
| LoRA dropout | 0.05 | Regularization |
| Quantization | int-8 | Via bitsandbytes |
| Learning rate | 1e-3 | Higher than usual due to LoRA |
| Epochs | 5 | |
| Max source length | 85th percentile | ~512 tokens |
| Max target length | 90th percentile | ~128 tokens |

---

## Benchmarks

| Approach | Model | GPU Required | ROUGE-1 | Checkpoint Size | Approx. Cost |
|---|---|---|---|---|---|
| Full fine-tune | FLAN-T5-XXL | 8× A100 40GB | ~47% | ~40 GB | ~$322 |
| Full fine-tune | FLAN-T5-Base | 1× GPU | 47.23% | ~1 GB | Low |
| **LoRA + int-8** | **FLAN-T5-XXL** | **1× GPU (18GB+)** | **50.39%** | **84 MB** | **Very low** |

---

## Limitations

- **Inference still requires 18GB+ VRAM** — the base model (frozen) is large even in int-8
- **LoRA rank is fixed** — changing `r` after training requires retraining
- **Single task fine-tuning** — this adapter is specialized for summarization; a new adapter is needed for other tasks (though the base model is shared)
- **Evaluation takes ~45 minutes** on a single GPU over the full test set

---

## References

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) — Hu et al., 2021
- [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339) — Dettmers et al., 2022
- [Hugging Face PEFT Library](https://github.com/huggingface/peft)
- [SAMSum Dataset](https://huggingface.co/datasets/samsum) — Gliwa et al., 2019
- [FLAN-T5 Model Card](https://huggingface.co/google/flan-t5-xxl)
- [Original Tutorial by philschmid](https://www.philschmid.de/fine-tune-flan-t5-peft)
