# NovClass
NovClass
# NovClass: Multi-Level Novelty Classification for Academic Papers

> Core implementation and sample data for automatic multi-level novelty classification of academic papers.

This repository provides the core code and sample data format for **NovClass**, a multi-level novelty classification taxonomy for academic papers.

NovClass aims to identify different types of novelty expressed in academic papers and organize them into a hierarchical taxonomy. The project investigates automatic novelty classification using pre-trained language models and large language models.

---

## Overview & Task

Novelty is an important dimension for understanding the innovative contributions of academic papers. However, novelty can be expressed in different forms and at different levels of granularity.

NovClass organizes novelty into first-level and second-level categories.

### First-Level Categories

| Category     | Description                                       |
| ------------ | ------------------------------------------------- |
| `new-method` | Novelty related to research methods               |
| `new-theory` | Novelty related to theories or theoretical models |
| `new-result` | Novelty related to research findings or results   |

### Second-Level Categories

Method novelty is further divided into:

* `method-proposed`
* `method-improvement`
* `method-application`

Theory novelty is further divided into:

* `theory-proposed`
* `theory-improvement`
* `theory-application`

`new-result` is not further divided into second-level categories.

Given the title and abstract of an academic paper, the models predict its corresponding novelty type or types.

---

## Repository Structure

```text
NovClass/
├── README.md
├── data/
│   ├── train.csv
│   ├── validation.csv
│   ├── test.csv
│   └── validation_sample.jsonl
└── src/
    ├── roberta_base_train_EN.py
    ├── llm_train.py
    └── llm_evaluate.py
```

---

## ⚠️ Data Availability

> Note: This repository provides sample data and the expected data format for reproducing the main classification pipeline.

The full dataset used in the study is not included in this repository. Users may prepare their own academic paper data and convert them into the required CSV or JSONL format before running the code.

The `data/` directory contains sample files illustrating the expected input format.

---

## Models & Evaluation

This repository provides representative implementations for two model families.

| Model Family               | Implementation        | Task                                           |
| -------------------------- | --------------------- | ---------------------------------------------- |
| Pre-trained language model | RoBERTa               | First- and second-level novelty classification |
| Large language model       | Llama 3.1 8B Instruct | Multi-level novelty classification             |

### RoBERTa

`src/roberta_base_train_EN.py` provides the training and evaluation pipeline for:

* first-level novelty classification;
* second-level method novelty classification;
* second-level theory novelty classification.

### Large Language Model

`src/llm_train.py` provides the LoRA/QLoRA fine-tuning pipeline for instruction-tuned large language models.

`src/llm_evaluate.py` loads the base model and the trained LoRA adapter, generates novelty predictions, and calculates classification metrics.

The evaluation includes precision, recall, and F1 scores at the class and overall levels.

---

## Data Format

### CSV Format

The RoBERTa training script uses CSV files containing paper text and novelty labels.

The main text field is:

```text
title+abstract
```

The label fields include:

```text
new-method
new-theory
new-result
method-proposed
method-improvement
method-application
theory-proposed
theory-improvement
theory-application
```

A simplified example is shown below:

```csv
title+abstract,new-method,new-theory,new-result,method-proposed,method-improvement,method-application,theory-proposed,theory-improvement,theory-application
"This paper proposes a new method for...",1,0,0,1,0,0,0,0,0
```

### JSONL Format

The large language model uses JSONL files.

Each line represents one sample:

```json
{
  "instruction": "Classify the novelty type of the following academic paper.",
  "input": "Title and abstract of the paper...",
  "output": "First-layer: New Method; Second-layer: Proposed"
}
```

Multiple novelty labels can be included when applicable.

---

## Installation

Install the required Python packages:

```bash
pip install torch transformers datasets peft trl bitsandbytes scikit-learn numpy pandas tqdm
```

The exact package versions may be adjusted according to the local CUDA and PyTorch environment.

---

## Quick Start

### Train and Evaluate RoBERTa

Run the script from the repository root directory:

```bash
python src/roberta_base_train_EN.py
```

The script automatically reads:

```text
data/train.csv
data/validation.csv
data/test.csv
```

Training outputs and model checkpoints are saved to an automatically generated `outputs/` directory.

### Fine-Tune a Large Language Model

Example:

```bash
python src/llm_train.py \
  --model_name_or_path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --train_path data/train_sample.jsonl \
  --test_path data/validation_sample.jsonl \
  --output_dir outputs/llama31_novclass \
  --use_peft_lora True \
  --use_4bit_quantization True \
  --max_seq_len 2048 \
  --max_src_length 1800 \
  --num_train_epochs 3 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 2e-4
```

Model identifiers and training parameters can be modified according to the available computing environment.

### Evaluate a Fine-Tuned Large Language Model

Before running the evaluation script, modify the following paths in `src/llm_evaluate.py`:

```python
BASE_MODEL_DIR = "meta-llama/Meta-Llama-3.1-8B-Instruct"
ADAPTER_DIR = Path("/path/to/your/trained_adapter")
```

Then run:

```bash
python src/llm_evaluate.py
```

The script generates prediction results and calculates per-class and overall evaluation metrics.

---

## Notes

* Only sample data are provided in this repository.
* Large model checkpoints and trained model weights are not included.
* Local model and adapter paths should be modified according to the user's environment.
* The `outputs/` directory is generated during model training and does not need to be uploaded to the repository.
* The released code is intended to document the main experimental pipeline and support reproduction of the novelty classification experiments.

---

## Citation

If you use NovClass or the code in this repository in your research, please cite the corresponding paper.

```bibtex
@inproceedings{novclass,
  title     = {NovClass: Multi-Level Novelty Classification for Academic Papers},
  author    = {},
  booktitle = {},
  year      = {2026}
}
```

---

## Contact

For questions about the code, data format, or reproduction details, please open an issue in this repository.
