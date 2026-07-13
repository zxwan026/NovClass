# 📚 NovClass: Multi-level Novelty Classification of Academic Papers Using Large Language Models

> Core implementation and sample data structures for automatic multi-level novelty classification of academic papers.

This repository provides the core implementation and sample data structures for **NovClass**, a multi-level novelty classification taxonomy for academic papers.

NovClass identifies different types of novelty expressed in paper titles and abstracts and organizes them into a hierarchical taxonomy. This project investigates automatic novelty classification using pre-trained language models and large language models.

---

## Overview

Novelty is an important dimension for understanding the innovative contributions of academic papers. However, novelty may be reflected in different types of contributions and at different levels of granularity.

NovClass organizes academic novelty into first-level categories and second-level subcategories.

### First-Level Categories

| Category | Description |
|---|---|
| `Method innovation` | Method innovation refers to novelty in methods, tools, or research design. |
| `Theory innovation` | Theory innovation refers to novelty in concepts, perspectives, or theories. |
| `Result innovation` | Result innovation refers to novelty in insights, interpretations, or findings. |

### Second-Level Categories

Method innovation is further divided into:

- `method-proposed`
- `method-improvement`
- `method-application`

Theory innovation is further divided into:

- `theory-proposed`
- `theory-improvement`
- `theory-application`

Result innovation is not further divided into second-level subcategories.

Given the title and abstract of an academic paper, the models predict one or more first-level novelty categories and, where applicable, the corresponding second-level subcategories.

The task is formulated as a hierarchical multi-label classification problem because one paper may contain multiple types of novelty.

---

## Repository Structure

```text
NovClass/
├── README.md
├── data/
│   ├── sample.csv
│   └── sample.jsonl
└── src/
    ├── roberta_base_train_EN.py
    ├── llm_train.py
    └── llm_evaluate.py
```

---

## 📦 Data Availability

This repository provides two sample files to demonstrate the data structures used in NovClass:

- `data/sample.csv` demonstrates the format used for pre-trained language model experiments.
- `data/sample.jsonl` demonstrates the instruction-based format used for large language model training and evaluation.

The complete training, validation, and test datasets used in the study are not included in this repository.

The sample files are provided only to illustrate the expected data structure and file format.

---

## 🤖 Models and Evaluation

This repository provides representative implementations for two model families.

| Model Family | Implementation | Task |
|---|---|---|
| Pre-trained language model | RoBERTa-base | Multi-level novelty classification |
| Large language model | Llama 3.1 8B Instruct | Multi-level novelty classification |

## 🤖 Models and Evaluation

This repository implements the same multi-level novelty classification task using two model families: pre-trained language models and large language models.

Both model families are used for:

- first-level novelty classification, including method innovation, theory innovation, and result innovation;
- second-level method innovation classification, including proposed, improvement, and application;
- second-level theory innovation classification, including proposed, improvement, and application.

###  Pre-trained Language Model

`src/roberta_base_train_EN.py` provides the training and evaluation pipeline for RoBERTa-base.

The first-level task is implemented as a multi-label classification task. The second-level method and theory tasks are implemented as two separate three-class classification tasks.

###  Large Language Model

`src/llm_train.py` provides the LoRA/QLoRA fine-tuning pipeline for instruction-tuned large language models.

`src/llm_evaluate.py` loads the base model and the trained LoRA adapter, generates first- and second-level novelty classification results, and calculates evaluation metrics.

Unlike the RoBERTa-based implementation, the large language model produces first- and second-level labels through a unified instruction-based classification format.

Both model families are evaluated using precision, recall, and F1 score at the category and overall levels.
## 🧾 Data Format

### CSV Format

The `data/sample.csv` file demonstrates the data structure used for pre-trained language model experiments.

Each row represents one academic paper. The `title+abstract` column contains the paper title and abstract, while the remaining columns contain binary novelty labels.

| Column | Description |
|---|---|
| `title+abstract` | The combined title and abstract of the paper |
| `new-method` | First-level method innovation label |
| `new-theory` | First-level theory innovation label |
| `new-result` | First-level result innovation label |
| `method-proposed` | A new method, tool, technique, or research design is proposed |
| `method-improvement` | An existing method is improved or combined |
| `method-application` | An existing method is applied in a new context |
| `theory-proposed` | A new concept, perspective, framework, model, or theory is proposed |
| `theory-improvement` | An existing theory or theoretical model is improved |
| `theory-application` | An existing theory is applied in a new context |

The value `1` indicates that the corresponding novelty category is present, while `0` indicates that it is absent.

A paper may contain more than one first-level novelty category. Therefore, the first-level labels are not mutually exclusive.

Example:

```csv
title+abstract,new-method,new-theory,new-result,method-proposed,method-improvement,method-application,theory-proposed,theory-improvement,theory-application
"Example Paper A<abstract>This study introduces a new indexing procedure and reports a new evaluation finding.",1,0,1,1,0,0,0,0,0
"Example Paper B<abstract>This study applies an established conceptual framework to a new information-sharing context.",0,1,0,0,0,0,0,0,1
"Example Paper C<abstract>This study combines two analysis procedures to improve classification performance.",1,0,0,0,1,0,0,0,0
```

---

### JSONL Format

The `data/sample.jsonl` file demonstrates the instruction-based data structure used for large language model training and evaluation.

Each line contains one independent JSON object with the following fields:

| Field | Description |
|---|---|
| `instruction` | The classification instruction, including the NovClass taxonomy, category definitions, decision rules, and output requirements |
| `input` | The title and abstract of the paper to be classified |
| `output` | The corresponding novelty classification result |

Example:

```json
{
  "instruction": "### Novelty Classification System\nClassify the following paper according to the NovClass taxonomy and return all applicable categories in the required format.",
  "input": "Example Paper A<abstract>This study introduces a new indexing procedure and reports a new evaluation finding.",
  "output": "### Output - Novelty Type (NT): first-layer: New Method; second-layer: Method-proposed, first-layer: New Result"
}
```

In a JSONL file, each JSON object is stored on a separate line.

---

## Output Format

The large language model produces the classification result using a fixed output prefix. When multiple novelty types are identified, the labels are separated by commas.

Example:

```text
### Output - Novelty Type (NT): first-layer: New Method; second-layer: Method-application, first-layer: New Result
```

Result innovation has no second-level subcategory. If no supported novelty category is identified, the output is `None`.

---

## Installation

Install the required Python packages:

```bash
pip install torch transformers datasets peft trl bitsandbytes accelerate scikit-learn numpy pandas tqdm tensorboard
```

The exact package versions may be adjusted according to the local CUDA, PyTorch, Transformers, and TRL environments.

---

## 🚀 Quick Start

### Train and Evaluate RoBERTa-base

Before running the RoBERTa script, prepare the following CSV files according to the structure demonstrated in `data/sample.csv`:

```text
data/train.csv
data/validation.csv
data/test.csv
```

Run the script from the repository root directory:

```bash
python src/roberta_base_train_EN.py
```

The script trains and evaluates:

1. the first-level multi-label classification model;
2. the method innovation second-level classification model;
3. the theory innovation second-level classification model.

Training outputs and model checkpoints are saved to an automatically generated `outputs/` directory.

The complete training, validation, and test CSV files are not included in this repository.

---

### Fine-Tune a Large Language Model

Prepare the training and validation files according to the structure demonstrated in `data/sample.jsonl`.

Example:

```bash
python src/llm_train.py \
  --model_name_or_path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --seed 100 \
  --train_path /path/to/train.jsonl \
  --test_path /path/to/test.jsonl \
  --add_special_tokens False \
  --append_concat_token False \
  --splits train,test \
  --max_seq_len 2048 \
  --max_src_length 2500 \
  --num_train_epochs 3 \
  --logging_steps 50 \
  --log_level info \
  --logging_strategy steps \
  --eval_strategy epoch \
  --save_strategy steps \
  --save_steps 500 \
  --bf16 True \
  --packing False \
  --learning_rate 1e-4 \
  --lr_scheduler_type cosine \
  --weight_decay 1e-4 \
  --warmup_ratio 0.0 \
  --max_grad_norm 1.0 \
  --output_dir outputs/llama_output \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --gradient_checkpointing True \
  --use_reentrant False \
  --use_liger_kernel False \
  --use_flash_attn False \
  --use_peft_lora True \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.1 \
  --lora_target_modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --use_4bit_quantization True \
  --use_nested_quant True \
  --bnb_4bit_quant_type nf4 \
  --bnb_4bit_compute_dtype bfloat16 \
  --bnb_4bit_quant_storage_dtype bfloat16
```


The model identifier, dataset paths, output directory, and training parameters can be modified according to the available computing environment.

The `data/sample.jsonl` file is provided only to demonstrate the required data structure and should not be treated as a complete training dataset.

---

### Evaluate a Fine-Tuned Large Language Model

Before running the evaluation script, modify the following configuration in `src/llm_evaluate.py`:

```python
BASE_MODEL_DIR = "meta-llama/Meta-Llama-3.1-8B-Instruct"
ADAPTER_DIR = Path("/path/to/your/trained_adapter")
VAL_PATH = Path("/path/to/your/validation.jsonl")
```

To test whether the evaluation script can read the sample data structure, `VAL_PATH` may be temporarily set to:

```python
VAL_PATH = DATA_DIR / "sample.jsonl"
```

Then run:

```bash
python src/llm_evaluate.py
```

The script generates prediction records and calculates per-class, micro-averaged, and macro-averaged evaluation metrics.

---

## 📝 Notes

- This repository provides sample CSV and JSONL files for data structure demonstration.
- The complete datasets used in the study are not included.
- The CSV format is used for pre-trained language model experiments.
- The JSONL format is used for large language model training and evaluation.
- Large model checkpoints and trained model weights are not included.
- Users should modify the model, dataset, output, and LoRA adapter paths according to their local environment.
- The `outputs/` directory is generated automatically during training and does not need to be uploaded to the repository.

---

## 📖 Citation

If you use NovClass or the code in this repository in your research, please cite the corresponding paper.

```bibtex
@inproceedings{novclass,
  title     = {NovClass: Multi-level Novelty Classification of Academic Papers Using Large Language Models},
  author    = {},
  booktitle = {},
  year      = {2026}
}
```

The complete citation information will be updated after publication.

---

## 📮 Contact

For questions about the code, data structures, or experimental reproduction, please open an issue in this repository.
