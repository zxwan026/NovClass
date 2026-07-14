import os, json, re
from pathlib import Path
from collections import Counter, defaultdict
from tqdm import tqdm

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel



# 1 File paths (update them for your environment)

# Repository directories
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"

# Hugging Face model identifier or local model path
BASE_MODEL_DIR = "meta-llama/Meta-Llama-3.1-8B-Instruct"

# Path to the locally saved LoRA adapter
ADAPTER_DIR = Path("/path/to/your/llama_output_1500")

# Evaluation data
VAL_PATH = DATA_DIR / "validation_sample.jsonl"

# Output files
OUT_JSONL = DATA_DIR / "llama31_validation_predictions.jsonl"
OUT_METRICS = DATA_DIR / "llama31_validation_metrics_per_class.json"


FIXED_PREFIX_TEXT = "### Output - Novelty Type (NT): "

# Keep the maximum source length at 2048 tokens
MAX_SRC_TOKENS = 2048

MAX_NEW_TOKENS = 80
INCLUDE_NONE_AS_CLASS = True



# 2 Utility functions for label normalization and parsing
def norm_spaces(s: str) -> str:
    s = (s or "").strip()
    s = " ".join(s.split())
    return s


def gold_to_full(gold: str) -> str:
    """Convert either a full output or an answer body to the full output format."""
    if gold is None:
        return FIXED_PREFIX_TEXT + "None"

    g = str(gold).strip()

    if g.startswith(FIXED_PREFIX_TEXT):
        return g

    if g.lower().strip() == "none":
        return FIXED_PREFIX_TEXT + "None"

    return FIXED_PREFIX_TEXT + g


def extract_body_from_gen(gen_text: str) -> str:
    """Extract and clean the classification body from generated text."""
    s = (gen_text or "").strip()

    if not s:
        return "None"

    # Remove special-token strings that may remain after decoding
    s = s.replace("<|eot_id|>", "")
    s = s.replace("<|end_of_text|>", "")
    s = s.strip()

    # Keep only the first generated line
    s = s.splitlines()[0].strip()

    if s.startswith(FIXED_PREFIX_TEXT):
        s = s[len(FIXED_PREFIX_TEXT):].strip()

    return s if s else "None"


def parse_labels(full_or_body: str):
    """Parse the output into a set of first- and second-level label pairs."""
    s = (full_or_body or "").strip()

    if s.startswith(FIXED_PREFIX_TEXT):
        s = s[len(FIXED_PREFIX_TEXT):].strip()

    if s == "" or s.lower() == "none":
        return set()

    # Split multiple labels by commas
    chunks = [c.strip() for c in s.split(",") if c.strip()]
    out = set()

    for ch in chunks:
        m1 = re.search(r"first-layer\s*:\s*([^;]+)", ch, flags=re.I)
        first = m1.group(1).strip() if m1 else None

        m2 = re.search(r"second-layer\s*:\s*([^;]+)", ch, flags=re.I)
        second = m2.group(1).strip() if m2 else None

        if not first:
            continue

        first_norm = first.strip()
        second_norm = None if second is None else second.strip()

        if second_norm and second_norm.lower() in ["none", "not applicable", "n/a", "na"]:
            second_norm = None

        # New Result has no second-level category
        if first_norm.lower() == "new result":
            out.add(("New Result", None))
        else:
            out.add((first_norm, second_norm))

    return out


def labels_with_none_class(label_set):
    """Map an empty label set to the optional None class."""
    if label_set:
        return label_set
    return {("None", None)}



# 3 Construct the Llama 3.1 Instruct prompt and run inference

@torch.inference_mode()
def build_prompt(sample, tokenizer):
    """Build an evaluation prompt consistent with the training format."""
    instruction = sample.get("instruction", "")
    inp = sample.get("input", "")

    prompt_text = str(instruction) + str(inp)

    messages = [
        {"role": "user", "content": prompt_text}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Append the fixed output prefix after the assistant header, as in training
    prompt = prompt + FIXED_PREFIX_TEXT

    return prompt


@torch.inference_mode()
def generate_one(model, tokenizer, sample, eot_token_id):
    prompt = build_prompt(sample, tokenizer)

    enc = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False
    )

    input_ids = enc["input_ids"].to(model.device)
    attn_mask = enc["attention_mask"].to(model.device)

    # Keep MAX_SRC_TOKENS at 2048
    # Keep the final tokens when the input exceeds the maximum length
    if input_ids.shape[1] > MAX_SRC_TOKENS:
        input_ids = input_ids[:, -MAX_SRC_TOKENS:]
        attn_mask = attn_mask[:, -MAX_SRC_TOKENS:]

    out = model.generate(
        input_ids=input_ids,
        attention_mask=attn_mask,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        top_p=1.0,
        eos_token_id=eot_token_id,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )

    new_tokens = out[0, input_ids.shape[1]:]
    gen_raw = tokenizer.decode(new_tokens, skip_special_tokens=True)

    body = extract_body_from_gen(gen_raw)
    full = FIXED_PREFIX_TEXT + body

    return full, gen_raw, prompt



# 4 Compute per-class PRF1 scores for multilabel classification

def compute_per_class_prf1(pred_sets, gold_sets, include_none=True):
    """Compute per-class, micro-averaged, and macro-averaged PRF1 scores."""
    if include_none:
        pred_sets = [labels_with_none_class(s) for s in pred_sets]
        gold_sets = [labels_with_none_class(s) for s in gold_sets]

    all_labels = set()

    for p, g in zip(pred_sets, gold_sets):
        all_labels |= p
        all_labels |= g

    all_labels = sorted(all_labels, key=lambda x: (x[0] or "", x[1] or ""))

    stats = {
        lab: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "support": 0
        }
        for lab in all_labels
    }

    for pset, gset in zip(pred_sets, gold_sets):
        for lab in all_labels:
            in_p = lab in pset
            in_g = lab in gset

            if in_g:
                stats[lab]["support"] += 1

            if in_p and in_g:
                stats[lab]["tp"] += 1
            elif in_p and not in_g:
                stats[lab]["fp"] += 1
            elif not in_p and in_g:
                stats[lab]["fn"] += 1

    per_class = {}

    for lab, d in stats.items():
        tp, fp, fn = d["tp"], d["fp"], d["fn"]

        prec = tp / (tp + fp + 1e-12)
        rec = tp / (tp + fn + 1e-12)
        f1 = 2 * prec * rec / (prec + rec + 1e-12)

        per_class[lab] = {
            **d,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }

    TP = sum(per_class[lab]["tp"] for lab in all_labels)
    FP = sum(per_class[lab]["fp"] for lab in all_labels)
    FN = sum(per_class[lab]["fn"] for lab in all_labels)

    micro_p = TP / (TP + FP + 1e-12)
    micro_r = TP / (TP + FN + 1e-12)
    micro_f = 2 * micro_p * micro_r / (micro_p + micro_r + 1e-12)

    valid_labs = [lab for lab in all_labels if per_class[lab]["support"] > 0]

    macro_p = sum(per_class[lab]["precision"] for lab in valid_labs) / (len(valid_labs) + 1e-12)
    macro_r = sum(per_class[lab]["recall"] for lab in valid_labs) / (len(valid_labs) + 1e-12)
    macro_f = sum(per_class[lab]["f1"] for lab in valid_labs) / (len(valid_labs) + 1e-12)

    return per_class, {
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f,
        "num_labels": len(all_labels),
        "num_valid_labels(support>0)": len(valid_labs),
    }



# 5 Load the tokenizer

tokenizer = AutoTokenizer.from_pretrained(
    str(BASE_MODEL_DIR),
    trust_remote_code=True,
    use_fast=True,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"

# Use <|eot_id|> to mark the end of a Llama 3.1 Instruct conversation turn
eot_token_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
if eot_token_id is None or eot_token_id == tokenizer.unk_token_id:
    eot_token_id = tokenizer.eos_token_id



# 6 Load the 4-bit base model and adapter

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

base_model = AutoModelForCausalLM.from_pretrained(
    str(BASE_MODEL_DIR),
    quantization_config=bnb_config,
    trust_remote_code=True,
    device_map="auto",
)

base_model.config.use_cache = True

if base_model.config.pad_token_id is None:
    base_model.config.pad_token_id = tokenizer.pad_token_id

model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
model.eval()
model.config.use_cache = True

print("Loaded Llama 3.1 base + adapter OK.")
print("BASE_MODEL_DIR:", BASE_MODEL_DIR)
print("ADAPTER_DIR:", ADAPTER_DIR)
print("VAL_PATH:", VAL_PATH)
print("eot_token_id:", eot_token_id)
print("pad_token_id:", tokenizer.pad_token_id)



# 7 Read the evaluation set, run inference, and write the JSONL output

samples = []

with open(VAL_PATH, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            samples.append(json.loads(line))

pred_sets = []
gold_sets = []

with open(OUT_JSONL, "w", encoding="utf-8") as fw:
    for i, s in enumerate(tqdm(samples, desc="Infer validation")):
        pred_full, gen_raw, prompt = generate_one(
            model=model,
            tokenizer=tokenizer,
            sample=s,
            eot_token_id=eot_token_id
        )

        gold_full = gold_to_full(s.get("output"))

        pset = parse_labels(pred_full)
        gset = parse_labels(gold_full)

        pred_sets.append(pset)
        gold_sets.append(gset)

        rec = {
            "idx": i,
            "id": s.get("id", None),
            "article_doi": s.get("article_doi", None),

            "input_head": s.get("input", "")[:200] if s.get("input") else None,

            "pred_full": pred_full,
            "gold_full": gold_full,

            "pred_labels": [
                {"first": a, "second": b}
                for (a, b) in sorted(pset)
            ],
            "gold_labels": [
                {"first": a, "second": b}
                for (a, b) in sorted(gset)
            ],

            "gen_raw": gen_raw,
            "prompt_tokens": len(tokenizer.encode(prompt, add_special_tokens=False)),
        }

        fw.write(json.dumps(rec, ensure_ascii=False) + "\n")

print("Saved predictions to:", OUT_JSONL)



# 8 Compute per-class PRF1 and overall micro/macro scores

per_class, summary = compute_per_class_prf1(
    pred_sets,
    gold_sets,
    include_none=INCLUDE_NONE_AS_CLASS
)

print("\n===== SUMMARY =====")
for k, v in summary.items():
    print(f"{k}: {v}")


# Print per-class results in descending order of support
rows = []

for lab, d in per_class.items():
    rows.append((
        lab,
        d["support"],
        d["precision"],
        d["recall"],
        d["f1"],
        d["tp"],
        d["fp"],
        d["fn"]
    ))

rows.sort(key=lambda x: (-x[1], -x[4]))

print("\n===== PER-CLASS PRF1 (sorted by support) =====")

for lab, sup, p, r, f1, tp, fp, fn in rows:
    print(
        f"{lab} | support={sup:4d} | "
        f"P={p:.4f} R={r:.4f} F1={f1:.4f} | "
        f"tp={tp} fp={fp} fn={fn}"
    )


# Save the metrics to a JSON file
out_obj = {
    "summary": summary,
    "include_none_as_class": INCLUDE_NONE_AS_CLASS,
    "per_class": {
        f"{lab[0]}|{lab[1]}": d
        for lab, d in per_class.items()
    }
}

with open(OUT_METRICS, "w", encoding="utf-8") as f:
    json.dump(out_obj, f, ensure_ascii=False, indent=2)

print("\nSaved per-class metrics to:", OUT_METRICS)


import json, re, os
import pandas as pd
from IPython.display import display

OUT_JSONL = "/root/autodl-tmp/Qlora2/validation_predictions.jsonl"
FIXED_PREFIX_TEXT = "### Output - Novelty Type (NT): "
INCLUDE_NONE_AS_CLASS = True   # Treat an empty label set as the None class when computing PRF1

def parse_pairs(full_or_body: str):
    """Parse the output into hierarchical label pairs; map None to an empty set."""
    s = (full_or_body or "").strip()
    if s.startswith(FIXED_PREFIX_TEXT):
        s = s[len(FIXED_PREFIX_TEXT):].strip()
    if s == "" or s.lower() == "none":
        return set()

    chunks = [c.strip() for c in s.split(",") if c.strip()]
    out = set()
    for ch in chunks:
        m1 = re.search(r"first-layer\s*:\s*([^;]+)", ch, flags=re.I)
        first = m1.group(1).strip() if m1 else None
        m2 = re.search(r"second-layer\s*:\s*([^;]+)", ch, flags=re.I)
        second = m2.group(1).strip() if m2 else None
        if not first:
            continue

        if second and second.lower() in ["none", "not applicable", "n/a", "na"]:
            second = None

        if first.lower() == "new result":
            out.add(("New Result", None))
        else:
            out.add((first, second))
    return out

def to_first_labels(pairs_set):
    """Convert hierarchical label pairs into first-level labels."""
    return {a for (a, b) in pairs_set if a is not None}

def to_fine_labels(pairs_set):
    """Convert hierarchical label pairs into fine-grained labels."""
    labs = set()
    for a, b in pairs_set:
        if a == "New Result":
            labs.add("New Result")
        else:
            labs.add(f"{a}|{b}")
    return labs

def add_none_if_empty(label_set):
    """Map an empty label set to the None class."""
    return label_set if label_set else {"None"}

def prf1_multilabel(pred_label_sets, gold_label_sets):
    """Compute per-class PRF1 scores for multilabel predictions."""
    # label universe
    all_labels = set()
    for p, g in zip(pred_label_sets, gold_label_sets):
        all_labels |= p
        all_labels |= g
    all_labels = sorted(all_labels)

    # stats per label
    rows = []
    for lab in all_labels:
        tp = fp = fn = support = 0
        for pset, gset in zip(pred_label_sets, gold_label_sets):
            in_p = lab in pset
            in_g = lab in gset
            if in_g:
                support += 1
            if in_p and in_g:
                tp += 1
            elif in_p and (not in_g):
                fp += 1
            elif (not in_p) and in_g:
                fn += 1
        prec = tp / (tp + fp + 1e-12)
        rec  = tp / (tp + fn + 1e-12)
        f1   = 2*prec*rec / (prec + rec + 1e-12)
        rows.append({
            "label": lab,
            "support": support,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "tp": tp, "fp": fp, "fn": fn
        })

    df = pd.DataFrame(rows).sort_values(["support","f1"], ascending=[False, False]).reset_index(drop=True)

    # micro/macro
    TP = df["tp"].sum()
    FP = df["fp"].sum()
    FN = df["fn"].sum()
    micro_p = TP / (TP + FP + 1e-12)
    micro_r = TP / (TP + FN + 1e-12)
    micro_f = 2*micro_p*micro_r / (micro_p + micro_r + 1e-12)

    valid = df[df["support"] > 0]
    macro_p = valid["precision"].mean() if len(valid) else 0.0
    macro_r = valid["recall"].mean() if len(valid) else 0.0
    macro_f = valid["f1"].mean() if len(valid) else 0.0

    summary = pd.DataFrame([{
        "num_samples": len(pred_label_sets),
        "num_labels": len(df),
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f,
    }])
    return summary, df

# ====== load jsonl ======
if not os.path.exists(OUT_JSONL):
    raise FileNotFoundError(f"找不到 {OUT_JSONL}，请先生成 validation_predictions.jsonl")

pairs_pred, pairs_gold = [], []
with open(OUT_JSONL, "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        pairs_pred.append(parse_pairs(obj["pred_full"]))
        pairs_gold.append(parse_pairs(obj["gold_full"]))

# ====== First-level label sets ======
pred_first = [to_first_labels(s) for s in pairs_pred]
gold_first = [to_first_labels(s) for s in pairs_gold]
if INCLUDE_NONE_AS_CLASS:
    pred_first = [add_none_if_empty(s) for s in pred_first]
    gold_first = [add_none_if_empty(s) for s in gold_first]

# ====== Fine-grained label sets ======
pred_fine = [to_fine_labels(s) for s in pairs_pred]
gold_fine = [to_fine_labels(s) for s in pairs_gold]
if INCLUDE_NONE_AS_CLASS:
    pred_fine = [add_none_if_empty(s) for s in pred_fine]
    gold_fine = [add_none_if_empty(s) for s in gold_fine]

pd.set_option("display.max_rows", 200)
pd.set_option("display.max_colwidth", 200)

summary_first, df_first = prf1_multilabel(pred_first, gold_first)
display(summary_first)
display(df_first)


summary_fine, df_fine = prf1_multilabel(pred_fine, gold_fine)
display(summary_fine)
display(df_fine)
