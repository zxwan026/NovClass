# First-level training
# Import required libraries
from datasets import load_dataset, Dataset
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer
)
from peft import get_peft_model, LoraConfig
import torch
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"

# Dataset path
data_path = DATA_DIR

# Load CSV files
dataset = load_dataset(
    "csv",
    data_files={
        "train": str(data_path / "train.csv"),
        "validation": str(data_path / "validation.csv"),
        "test": str(data_path / "test.csv")
    }
)

# Print information about the original dataset
print("Original dataset columns:", dataset["train"].column_names)
print("First record:", dataset["train"][0])
print("title+abstract type:", type(dataset["train"][0]["title+abstract"]))

# Check data quality and ensure that text fields are strings
def check_text_data(dataset_split, split_name):
    print(f"\nChecking {split_name} data:")
    for i in range(min(5, len(dataset_split))):  # Check the first five samples
        text = dataset_split[i]["title+abstract"]
        print(f"Sample {i}: type={type(text)}, length={len(text) if isinstance(text, str) else 'N/A'}")
        if not isinstance(text, str):
            print(f"  Warning: Sample {i} has a non-string Text field!")

check_text_data(dataset["train"], "training set")
check_text_data(dataset["validation"], "validation set")

# Clean the data and ensure that all text values are strings
def clean_text_data(example):
    if "title+abstract" in example:
        text = example["title+abstract"]
        if not isinstance(text, str):
            # If the value is not a string, convert it or use an empty string
            if text is None:
                example["title+abstract"] = ""
            else:
                example["title+abstract"] = str(text)
    return example

# Apply data cleaning
dataset = dataset.map(clean_text_data)

# Check data quality again
check_text_data(dataset["train"], "cleaned training set")
check_text_data(dataset["validation"], "cleaned validation set")

# Model configuration
model_checkpoint = "FacebookAI/roberta-base"

# Label mapping
id2label = {0: "new-method", 1: "new-theory", 2: "new-result"}
label2id = {"new-method": 0, "new-theory": 1, "new-result": 2}

# Load the model
model = AutoModelForSequenceClassification.from_pretrained(
    model_checkpoint, 
    num_labels=3,
    id2label=id2label, 
    label2id=label2id,
    problem_type="multi_label_classification"
)

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, add_prefix_space=True)

# Add the pad token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else '[PAD]'
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    model.resize_token_embeddings(len(tokenizer))

# Create a clean dataset and ensure proper text handling
def create_clean_dataset(split):
    # Extract text and ensure that it is a list of strings
    texts = []
    for i in range(len(dataset[split])):
        text = dataset[split][i]["title+abstract"]
        if not isinstance(text, str):
            text = str(text) if text is not None else ""
        texts.append(text)
    
    # Extract labels
    labels = []
    for i in range(len(dataset[split])):
        label_vec = [
            float(dataset[split][i].get("new-method", 0)),
            float(dataset[split][i].get("new-theory", 0)),
            float(dataset[split][i].get("new-result", 0))
        ]
        labels.append(label_vec)
    
    print(f"\n{split} split: first 3 Text examples:")
    for i in range(min(3, len(texts))):
        print(f"  Text {i}: '{texts[i][:50]}...'")
    
    print(f"{split} split: first 3 Label examples:")
    for i in range(min(3, len(labels))):
        print(f"  Label {i}: {labels[i]}")
    
    # Tokenization: ensure that a list of strings is passed
    tokenized = tokenizer(
        texts,  # This should be a list of strings
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors=None
    )
    
    # Create a clean dataset
    clean_data = {
        'input_ids': tokenized['input_ids'],
        'attention_mask': tokenized['attention_mask'],
        'labels': labels
    }
    
    return Dataset.from_dict(clean_data)

# Create a clean dataset
clean_train = create_clean_dataset("train")
clean_validation = create_clean_dataset("validation")

# Create the dataset dictionary
tokenized_dataset = {
    "train": clean_train,
    "validation": clean_validation
}

# Check the processed dataset
print("\nProcessed dataset columns:", tokenized_dataset["train"].column_names)
print("Example sample structure:")
sample = tokenized_dataset["train"][0]
for key in sample.keys():
    if key == 'labels':
        print(f"{key}: {sample[key]} (type: {type(sample[key])})")
    else:
        print(f"{key}: length={len(sample[key])} (type: {type(sample[key])})")

# Create the data collator
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# Evaluation function with F1, precision, recall, and related metrics
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    
    # Apply the sigmoid function to obtain probabilities
    sigmoid = torch.nn.Sigmoid()
    probs = sigmoid(torch.Tensor(predictions))
    
    # Use 0.5 as the threshold for binarization
    y_pred = np.zeros(probs.shape)
    y_pred[np.where(probs >= 0.5)] = 1
    
    # Ensure that labels are NumPy arrays
    labels = np.array(labels)
    
    # Compute multilabel metrics
    results = {}
    
    # 1. Accuracy
    accuracy = np.mean(np.all(y_pred == labels, axis=1))
    results["accuracy"] = accuracy
    
    # 2. Precision (macro average)
    precision = precision_score(labels, y_pred, average='macro', zero_division=0)
    results["precision"] = precision
    
    # 3. Recall (macro average)
    recall = recall_score(labels, y_pred, average='macro', zero_division=0)
    results["recall"] = recall
    
    # 4. F1 score (macro average)
    f1 = f1_score(labels, y_pred, average='macro', zero_division=0)
    results["f1"] = f1
    
    # 5. Detailed metrics for each label
    label_names = ["new-method", "new-theory", "new-result"]
    detailed_report = classification_report(
        labels, y_pred, 
        target_names=label_names,
        output_dict=True,
        zero_division=0
    )
    
    # Extract metrics for each label
    for label_name in label_names:
        results[f"{label_name}_precision"] = detailed_report[label_name]["precision"]
        results[f"{label_name}_recall"] = detailed_report[label_name]["recall"]
        results[f"{label_name}_f1"] = detailed_report[label_name]["f1-score"]
    
    return results

# Configure LoRA
peft_config = LoraConfig(
    task_type="SEQ_CLS",
    r=4,
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=['query', 'key', 'value']
)

# Convert the original model into a PEFT model
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

# Hyperparameters
lr = 1e-3
batch_size = 8
num_epochs = 3

# Define training arguments
training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR / "roberta_first_level"),
    learning_rate=lr,
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size,
    num_train_epochs=num_epochs,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",  # Use F1 as the criterion for selecting the best model
    greater_is_better=True,      # Higher F1 scores are better
    remove_unused_columns=False,
    logging_dir='./logs',
    logging_steps=10,
    disable_tqdm=True,
    report_to="tensorboard"      # Enable TensorBoard visualization
)

# Create the trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# Train the model
print("Starting training...")
trainer.train()

# Evaluate on the test set
print("\nEvaluating on the test set...")
clean_test = create_clean_dataset("test")
test_results = trainer.evaluate(clean_test)

# Print test-set evaluation results
print("\nTest-set evaluation results:")
for key, value in test_results.items():
    if key.startswith('eval_'):
        print(f"{key[5:]}: {value:.4f}")

# Print detailed metrics for each label
print("\nDetailed metrics for each label:")
label_names = ["new-method", "new-theory", "new-result"]
for label in label_names:
    print(f"{label}:")
    print(f"  Precision: {test_results[f'eval_{label}_precision']:.4f}")
    print(f"  Recall: {test_results[f'eval_{label}_recall']:.4f}")
    print(f"  F1 score: {test_results[f'eval_{label}_f1']:.4f}")


#  New-method training
import os
import json
import numpy as np
import torch

from datasets import load_dataset, Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    set_seed
)
from peft import get_peft_model, LoraConfig, TaskType
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report



#  Basic configuration

seed = 42
set_seed(seed)

data_path = DATA_DIR
model_checkpoint = "FacebookAI/roberta-base"
output_dir = str(OUTPUT_DIR / "roberta_method_second_level")

os.makedirs(output_dir, exist_ok=True)

TEXT_COL = "title+abstract"

method_labels = [
    "method-proposed",
    "method-improvement",
    "method-application"
]

id2label = {
    0: "method-proposed",
    1: "method-improvement",
    2: "method-application"
}
label2id = {v: k for k, v in id2label.items()}



#  Load data

dataset = load_dataset(
    "csv",
    data_files={
        "train": f"{data_path}/train.csv",
        "validation": f"{data_path}/validation.csv",
        "test": f"{data_path}/test.csv"
    }
)

print("Original dataset columns:", dataset["train"].column_names)
print("Training set size:", len(dataset["train"]))
print("Validation set size:", len(dataset["validation"]))
print("Test set size:", len(dataset["test"]))
print("First record:", dataset["train"][0])



# Text cleaning

def clean_text_data(example):
    text = example.get(TEXT_COL, "")
    if text is None:
        text = ""
    elif not isinstance(text, str):
        text = str(text)
    example[TEXT_COL] = text.strip()
    return example

dataset = dataset.map(clean_text_data)

def check_text_data(dataset_split, split_name, n=3):
    print(f"\nChecking {split_name} first {min(n, len(dataset_split))} samples:")
    for i in range(min(n, len(dataset_split))):
        text = dataset_split[i][TEXT_COL]
        print(f"Sample {i}: type={type(text)}, len={len(text)}")
        print(f"Text preview: {text[:120]}\n")

check_text_data(dataset["train"], "training set")
check_text_data(dataset["validation"], "validation set")



#  Label helper functions

def safe_int_label(x):
    if x is None:
        return 0
    try:
        return int(float(x))
    except:
        return 0

def get_method_class(row):
    """
    Convert method second-level labels into a single class:
    0 -> method-proposed
    1 -> method-improvement
    2 -> method-application

    Return None if the sample is not strictly single-label (all zeros or multiple ones).
    """
    vals = [safe_int_label(row.get(label, 0)) for label in method_labels]
    pos_idx = [i for i, v in enumerate(vals) if v == 1]

    if len(pos_idx) == 1:
        return pos_idx[0]
    return None



# Check the distribution of new-method samples

def inspect_method_distribution(dataset_split, split_name):
    parent_pos = 0
    valid = 0
    invalid = 0
    class_counts = {0: 0, 1: 0, 2: 0}

    for i in range(len(dataset_split)):
        row = dataset_split[i]

        if safe_int_label(row.get("new-method", 0)) != 1:
            continue

        parent_pos += 1
        cls = get_method_class(row)

        if cls is None:
            invalid += 1
        else:
            valid += 1
            class_counts[cls] += 1

    print(f"\n{split_name} method second-level label distribution:")
    print(f"  Number of samples with new-method=1: {parent_pos}")
    print(f"  Number of valid method second-level samples: {valid}")
    print(f"  Number of invalid/skipped samples: {invalid}")
    for cid in range(3):
        print(f"  {id2label[cid]}: {class_counts[cid]}")

inspect_method_distribution(dataset["train"], "training set")
inspect_method_distribution(dataset["validation"], "validation set")
inspect_method_distribution(dataset["test"], "test set")



# Tokenizer and model

tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, add_prefix_space=True)

if tokenizer.pad_token is None:
    if tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    else:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})

model = AutoModelForSequenceClassification.from_pretrained(
    model_checkpoint,
    num_labels=3,
    id2label=id2label,
    label2id=label2id,
    problem_type="single_label_classification"
)

model.resize_token_embeddings(len(tokenizer))



# Build the new-method second-level dataset

def create_method_dataset(split_name, max_length=512):
    texts = []
    labels = []
    raw_ids = []

    for i in range(len(dataset[split_name])):
        row = dataset[split_name][i]

        # Keep only samples where the first-level new-method label equals 1
        if safe_int_label(row.get("new-method", 0)) != 1:
            continue

        cls = get_method_class(row)
        if cls is None:
            continue

        text = row.get(TEXT_COL, "")
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)

        texts.append(text)
        labels.append(cls)
        raw_ids.append(str(row.get("id", i)))

    print(f"\n{split_name} First 3 new-method label examples:")
    for i in range(min(3, len(labels))):
        print(f"  Sample {i}: class_id={labels[i]}, class_name={id2label[labels[i]]}")

    tokenized = tokenizer(
        texts,
        truncation=True,
        padding=False,
        max_length=max_length
    )

    clean_data = {
        "input_ids": tokenized["input_ids"],
        "attention_mask": tokenized["attention_mask"],
        "labels": labels
    }

    return Dataset.from_dict(clean_data)

train_dataset = create_method_dataset("train")
valid_dataset = create_method_dataset("validation")
test_dataset = create_method_dataset("test")

tokenized_dataset = DatasetDict({
    "train": train_dataset,
    "validation": valid_dataset,
    "test": test_dataset
})

print("\nProcessed fields for the new-method task:", tokenized_dataset["train"].column_names)
print("Example sample for the new-method task:", tokenized_dataset["train"][0])



# Data collator

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)



# Evaluation function

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
        labels, preds, average="micro", zero_division=0
    )
    acc = accuracy_score(labels, preds)

    report = classification_report(
        labels,
        preds,
        labels=[0, 1, 2],
        target_names=[id2label[0], id2label[1], id2label[2]],
        output_dict=True,
        zero_division=0
    )

    results = {
        "accuracy": acc,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_micro": precision_micro,
        "recall_micro": recall_micro,
        "f1_micro": f1_micro,
    }

    for cid in range(3):
        label_name = id2label[cid]
        results[f"{label_name}_precision"] = report[label_name]["precision"]
        results[f"{label_name}_recall"] = report[label_name]["recall"]
        results[f"{label_name}_f1"] = report[label_name]["f1-score"]

    return results


#  LoRA

peft_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=4,
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=["query", "key", "value"],
    bias="none"
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()



# Training arguments

training_args = TrainingArguments(
    output_dir=output_dir,
    learning_rate=1e-4,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=4,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="steps",
    logging_steps=20,
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    greater_is_better=True,
    save_total_limit=2,
    remove_unused_columns=False,
    report_to="tensorboard",
    disable_tqdm=True,
    bf16=False
)



# Trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)



# Start training

print("\nStarting training for the new-method second-level model...")
trainer.train()



#  Validation/test-set evaluation

print("\nEvaluating the best model on the validation set...")
valid_results = trainer.evaluate(tokenized_dataset["validation"])

print("\nValidation-set evaluation results:")
for key, value in valid_results.items():
    if key.startswith("eval_"):
        print(f"{key[5:]}: {value:.4f}")

print("\nEvaluating on the test set...")
test_results = trainer.evaluate(tokenized_dataset["test"])

print("\nTest-set evaluation results:")
for key, value in test_results.items():
    if key.startswith("eval_"):
        print(f"{key[5:]}: {value:.4f}")

print("\nDetailed metrics for new-method second-level classification:")
for cid in range(3):
    label = id2label[cid]
    print(f"{label}:")
    print(f"  Precision: {test_results.get(f'eval_{label}_precision', 0):.4f}")
    print(f"  Recall:    {test_results.get(f'eval_{label}_recall', 0):.4f}")
    print(f"  F1:        {test_results.get(f'eval_{label}_f1', 0):.4f}")



#  Save the model and tokenizer

best_model_dir = os.path.join(output_dir, "best_model")
trainer.save_model(best_model_dir)
tokenizer.save_pretrained(best_model_dir)

print(f"\nNew-method second-level model saved to: {best_model_dir}")



# Prediction function for new-method labels

def predict_method_level2(text_list, trainer, tokenizer, max_length=512):
    model = trainer.model
    model.eval()

    encodings = tokenizer(
        text_list,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt"
    )

    device = model.device
    encodings = {k: v.to(device) for k, v in encodings.items()}

    with torch.no_grad():
        outputs = model(**encodings)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = np.argmax(probs, axis=-1)

    results = []
    for i, text in enumerate(text_list):
        item = {
            "text": text,
            "predicted_class_id": int(preds[i]),
            "predicted_class_name": id2label[int(preds[i])],
            "class_probabilities": {
                id2label[j]: float(probs[i][j]) for j in range(3)
            }
        }
        results.append(item)

    return results



# Test prediction examples

sample_texts = [
    "This paper proposes a novel neural architecture for information retrieval.",
    "We improve an existing retrieval method by introducing a lightweight ranking module.",
    "We apply an established method to a new archival domain."
]

pred_results = predict_method_level2(sample_texts, trainer, tokenizer)

print("\nNew-method second-level prediction example:")
for item in pred_results:
    print(json.dumps(item, ensure_ascii=False, indent=2))


#  New-theory training
import os
import json
import numpy as np
import torch

from datasets import load_dataset, Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    set_seed
)
from peft import get_peft_model, LoraConfig, TaskType
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report



# Basic configuration

seed = 42
set_seed(seed)

data_path = DATA_DIR
model_checkpoint = "FacebookAI/roberta-base"
output_dir = str(OUTPUT_DIR / "roberta_theory_second_level")

os.makedirs(output_dir, exist_ok=True)

TEXT_COL = "title+abstract"

theory_labels = [
    "theory-proposed",
    "theory-improvement",
    "theory-application"
]

id2label = {
    0: "theory-proposed",
    1: "theory-improvement",
    2: "theory-application"
}
label2id = {v: k for k, v in id2label.items()}



# Load data

dataset = load_dataset(
    "csv",
    data_files={
        "train": str(data_path / "train.csv"),
        "validation": str(data_path / "validation.csv"),
        "test": str(data_path / "test.csv")
    }
)

print("Original dataset columns:", dataset["train"].column_names)
print("Training set size:", len(dataset["train"]))
print("Validation set size:", len(dataset["validation"]))
print("Test set size:", len(dataset["test"]))
print("First record:", dataset["train"][0])



#  Text cleaning

def clean_text_data(example):
    text = example.get(TEXT_COL, "")
    if text is None:
        text = ""
    elif not isinstance(text, str):
        text = str(text)
    example[TEXT_COL] = text.strip()
    return example

dataset = dataset.map(clean_text_data)

def check_text_data(dataset_split, split_name, n=3):
    print(f"\nChecking {split_name} first {min(n, len(dataset_split))} samples:")
    for i in range(min(n, len(dataset_split))):
        text = dataset_split[i][TEXT_COL]
        print(f"Sample {i}: type={type(text)}, len={len(text)}")
        print(f"Text preview: {text[:120]}\n")

check_text_data(dataset["train"], "training set")
check_text_data(dataset["validation"], "validation set")



# Label helper functions

def safe_int_label(x):
    if x is None:
        return 0
    try:
        return int(float(x))
    except:
        return 0

def get_theory_class(row):
    """
    Convert theory second-level labels into a single class:
    0 -> theory-proposed
    1 -> theory-improvement
    2 -> theory-application

    Return None if the sample is not strictly single-label (all zeros or multiple ones).
    """
    vals = [safe_int_label(row.get(label, 0)) for label in theory_labels]
    pos_idx = [i for i, v in enumerate(vals) if v == 1]

    if len(pos_idx) == 1:
        return pos_idx[0]
    return None



#  Check the distribution of new-theory samples

def inspect_theory_distribution(dataset_split, split_name):
    parent_pos = 0
    valid = 0
    invalid = 0
    class_counts = {0: 0, 1: 0, 2: 0}

    for i in range(len(dataset_split)):
        row = dataset_split[i]

        if safe_int_label(row.get("new-theory", 0)) != 1:
            continue

        parent_pos += 1
        cls = get_theory_class(row)

        if cls is None:
            invalid += 1
        else:
            valid += 1
            class_counts[cls] += 1

    print(f"\n{split_name} theory second-level label distribution:")
    print(f"  Number of samples with new-theory=1: {parent_pos}")
    print(f"  Number of valid theory second-level samples: {valid}")
    print(f"  Number of invalid/skipped samples: {invalid}")
    for cid in range(3):
        print(f"  {id2label[cid]}: {class_counts[cid]}")

inspect_theory_distribution(dataset["train"], "training set")
inspect_theory_distribution(dataset["validation"], "validation set")
inspect_theory_distribution(dataset["test"], "test set")



# Tokenizer and model

tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, add_prefix_space=True)

if tokenizer.pad_token is None:
    if tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    else:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})

model = AutoModelForSequenceClassification.from_pretrained(
    model_checkpoint,
    num_labels=3,
    id2label=id2label,
    label2id=label2id,
    problem_type="single_label_classification"
)

model.resize_token_embeddings(len(tokenizer))



#  Build the new-theory second-level dataset

def create_theory_dataset(split_name, max_length=512):
    texts = []
    labels = []

    for i in range(len(dataset[split_name])):
        row = dataset[split_name][i]

        # Keep only samples where the first-level new-theory label equals 1
        if safe_int_label(row.get("new-theory", 0)) != 1:
            continue

        cls = get_theory_class(row)
        if cls is None:
            continue

        text = row.get(TEXT_COL, "")
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)

        texts.append(text)
        labels.append(cls)

    print(f"\n{split_name} First 3 new-theory label examples:")
    for i in range(min(3, len(labels))):
        print(f"  Sample {i}: class_id={labels[i]}, class_name={id2label[labels[i]]}")

    tokenized = tokenizer(
        texts,
        truncation=True,
        padding=False,
        max_length=max_length
    )

    clean_data = {
        "input_ids": tokenized["input_ids"],
        "attention_mask": tokenized["attention_mask"],
        "labels": labels
    }

    return Dataset.from_dict(clean_data)

train_dataset = create_theory_dataset("train")
valid_dataset = create_theory_dataset("validation")
test_dataset = create_theory_dataset("test")

tokenized_dataset = DatasetDict({
    "train": train_dataset,
    "validation": valid_dataset,
    "test": test_dataset
})

print("\nProcessed fields for the new-theory task:", tokenized_dataset["train"].column_names)
print("Example sample for the new-theory task:", tokenized_dataset["train"][0])



# Data collator

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)



#  Evaluation function

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
        labels, preds, average="micro", zero_division=0
    )
    acc = accuracy_score(labels, preds)

    report = classification_report(
        labels,
        preds,
        labels=[0, 1, 2],
        target_names=[id2label[0], id2label[1], id2label[2]],
        output_dict=True,
        zero_division=0
    )

    results = {
        "accuracy": acc,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_micro": precision_micro,
        "recall_micro": recall_micro,
        "f1_micro": f1_micro,
    }

    for cid in range(3):
        label_name = id2label[cid]
        results[f"{label_name}_precision"] = report[label_name]["precision"]
        results[f"{label_name}_recall"] = report[label_name]["recall"]
        results[f"{label_name}_f1"] = report[label_name]["f1-score"]

    return results



#  LoRA

peft_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=4,
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=["query", "key", "value"],
    bias="none"
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()



# Training arguments

training_args = TrainingArguments(
    output_dir=output_dir,
    learning_rate=1e-4,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=4,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="steps",
    logging_steps=20,
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    greater_is_better=True,
    save_total_limit=2,
    remove_unused_columns=False,
    report_to="tensorboard",
    disable_tqdm=True,
    bf16=False
)



# Trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)



# Start training

print("\nStarting training for the new-theory second-level model...")
trainer.train()



# Validation/test-set evaluation

print("\nEvaluating the best model on the validation set...")
valid_results = trainer.evaluate(tokenized_dataset["validation"])

print("\nValidation-set evaluation results:")
for key, value in valid_results.items():
    if key.startswith("eval_"):
        print(f"{key[5:]}: {value:.4f}")

print("\nEvaluating on the test set...")
test_results = trainer.evaluate(tokenized_dataset["test"])

print("\nTest-set evaluation results:")
for key, value in test_results.items():
    if key.startswith("eval_"):
        print(f"{key[5:]}: {value:.4f}")

print("\nDetailed metrics for new-theory second-level classification:")
for cid in range(3):
    label = id2label[cid]
    print(f"{label}:")
    print(f"  Precision: {test_results.get(f'eval_{label}_precision', 0):.4f}")
    print(f"  Recall:    {test_results.get(f'eval_{label}_recall', 0):.4f}")
    print(f"  F1:        {test_results.get(f'eval_{label}_f1', 0):.4f}")



# Save the model and tokenizer

best_model_dir = os.path.join(output_dir, "best_model")
trainer.save_model(best_model_dir)
tokenizer.save_pretrained(best_model_dir)

print(f"\nNew-theory second-level model saved to: {best_model_dir}")



#  Prediction function for new-theory labels

def predict_theory_level2(text_list, trainer, tokenizer, max_length=512):
    model = trainer.model
    model.eval()

    encodings = tokenizer(
        text_list,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt"
    )

    device = model.device
    encodings = {k: v.to(device) for k, v in encodings.items()}

    with torch.no_grad():
        outputs = model(**encodings)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = np.argmax(probs, axis=-1)

    results = []
    for i, text in enumerate(text_list):
        item = {
            "text": text,
            "predicted_class_id": int(preds[i]),
            "predicted_class_name": id2label[int(preds[i])],
            "class_probabilities": {
                id2label[j]: float(probs[i][j]) for j in range(3)
            }
        }
        results.append(item)

    return results



#  Test prediction examples

sample_texts = [
    "This study proposes a novel theoretical framework for understanding interdisciplinary knowledge flow.",
    "We refine an existing theoretical model by incorporating contextual moderation effects.",
    "We apply an established theory to the domain of digital heritage governance."
]

pred_results = predict_theory_level2(sample_texts, trainer, tokenizer)

print("\nNew-theory second-level prediction example:")
for item in pred_results:
    print(json.dumps(item, ensure_ascii=False, indent=2))
