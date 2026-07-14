# 📚 NovClass: Multi-level Novelty Classification of Academic Papers Using Large Language Models

> Core implementation and sample data structures for automatic multi-level novelty classification of academic papers.

This repository provides the core implementation and sample data structures for **NovClass**, a multi-level novelty classification taxonomy for academic papers.

NovClass identifies different types of novelty expressed in paper titles and abstracts and organizes them into a hierarchical taxonomy. This project investigates automatic novelty classification using pre-trained language models and large language models.

---

## 🔍 Overview

Novelty is an important dimension for understanding the innovative contributions of academic papers. However, novelty can take different forms and be expressed at different levels of granularity.

This project develops NovClass, a multi-level novelty taxonomy for systematically identifying and organizing different types of novelty in academic papers. It also evaluates the effectiveness of pre-trained language models and large language models for automatic novelty classification.


Given the title and abstract of an academic paper, the models perform first-level multi-label classification and, where applicable, branch-specific second-level single-label classification. A paper may contain multiple first-level novelty types, while each applicable method or theory innovation category is assigned one corresponding second-level subcategory.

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


---

## 🗂️ Repository Structure

```text
NovClass/
├── README.md
├── data/
│   ├── sample.csv
│   └── sample.jsonl
├── scripts/
│   ├── run_llm_train.sh
│   └── run_plm_train_evaluate.sh
└── src/
    ├── llm_evaluate.py
    ├── llm_train.py
    └── plm_train_evaluate.py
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
| Pre-trained language model | RoBERTa-base, BERT-base, SciBERT | Multi-level novelty classification |
| Large language model | DeepSeek LLM 7B Base, Qwen3-8B-Instruct, Llama 3.1 8B Instruct | Multi-level novelty classification |

This repository implements the same multi-level novelty classification task using two model families: pre-trained language models and large language models.

Both model families are used for:

- first-level novelty classification, including method innovation, theory innovation, and result innovation;
- second-level method innovation classification, including proposed, improvement, and application;
- second-level theory innovation classification, including proposed, improvement, and application.

### Pre-trained Language Model

`src/plm_train_evaluate.py` provides the training and evaluation pipeline for RoBERTa-base, BERT-base, and SciBERT.



### Large Language Model

`src/llm_train.py` provides the LoRA/QLoRA fine-tuning pipeline for large language models.

`src/llm_evaluate.py` loads the base model and the trained LoRA adapter, generates first- and second-level novelty classification results, and calculates evaluation metrics.


Both model families are evaluated using precision, recall, and F1 score at the category and overall levels.

---

## 🧾 Data Format

### CSV Format

The `data/sample.csv` file demonstrates the data structure used for pre-trained language model experiments.

Each row represents one academic paper. The `id` column provides the sample identifier, the `article_doi` column contains the article DOI, and the `title+abstract` column contains the combined paper title and abstract. The novelty label columns use binary values to indicate whether each novelty category is present.

| Column | Description |
|---|---|
| `id` | The sample identifier |
| `article_doi` | The DOI of the academic paper |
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


---

### JSONL Format

The `data/sample.jsonl` file demonstrates the instruction-based data structure used for large language model training and evaluation.

Each line contains one independent JSON object with the following fields:

| Field | Description |
|---|---|
| `instruction` | The classification instruction, including the NovClass taxonomy, category definitions, decision rules, and output requirements |
| `input` | The title and abstract of the paper to be classified |
| `output` | The corresponding novelty classification result |

---


## 💡 Installation

Install the required Python packages:

```bash
pip install torch transformers datasets peft trl bitsandbytes accelerate scikit-learn numpy pandas tqdm tensorboard
```

The exact package versions may be adjusted according to the local CUDA, PyTorch, Transformers, and TRL environments.

---

## 🚀 Quick Start

### Train and Evaluate Pre-trained Language Models

Before running the pre-trained language model script, prepare the following CSV files according to the structure demonstrated in `data/sample.csv`:

```text
data/train.csv
data/validation.csv
data/test.csv
```

The training configuration is provided in:

```text
scripts/run_plm_train_evaluate.sh
```

Run the script from the repository root directory:

```bash
bash scripts/run_plm_train_evaluate.sh
```

The script trains and evaluates:

1. the first-level multi-label classification model;
2. the method innovation second-level classification model;
3. the theory innovation second-level classification model.

Training outputs and model checkpoints are saved to an automatically generated `outputs/` directory.

The complete training, validation, and test CSV files are not included in this repository.

---

### Fine-Tune a Large Language Model

Prepare the training and test JSONL files according to the structure demonstrated in `data/sample.jsonl`.

The complete training command and hyperparameter settings are provided in:

```text
scripts/run_llm_train.sh
```

Run the script from the repository root directory:

```bash
bash scripts/run_llm_train.sh
```

The model identifier, training and test data paths, and output directory in the script should be modified according to the local computing environment.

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
