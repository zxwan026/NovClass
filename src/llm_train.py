import os
import sys
import json
from dataclasses import dataclass, field
from typing import Optional

import torch
from datasets import Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers import HfArgumentParser, TrainingArguments, set_seed
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig


# =========================
# Fixed output prefix (excluded from the training loss)
# =========================
FIXED_PREFIX_TEXT = "### Output - Novelty Type (NT): "


def build_llama31_prompt_dataset(data_path, tokenizer, max_len, max_src_len, is_skip=False):
    """
    Build the training or evaluation dataset for Llama 3.1 8B Instruct.

    Processing logic:
    1. Use the Llama 3.1 Instruct chat template to construct user/assistant turns.
    2. Append the fixed prefix ``### Output - Novelty Type (NT): `` to each prompt.
    3. Exclude the fixed prefix from the training loss.
    4. Compute the loss only on the output body, namely the classification result.
    5. Keep the original ``instruction``, ``input``, and ``output`` fields instead
       of converting the source data to a ``messages`` structure.
    """

    def _extract_body(output_text: str) -> str:
        """
        Extract the classification body from either supported output format.

        Supported formats:
        1. A body-only output:
           "Method-proposed"
           "None"

        2. A complete output containing the fixed prefix:
           "### Output - Novelty Type (NT): Method-proposed"
        """
        if output_text is None:
            return "None"

        s = str(output_text).strip()

        if s.startswith(FIXED_PREFIX_TEXT):
            return s[len(FIXED_PREFIX_TEXT):].strip()

        if FIXED_PREFIX_TEXT in s:
            return s.split(FIXED_PREFIX_TEXT, 1)[-1].strip()

        return s

    def _encode_user_prompt(prompt_text: str):
        """
        Encode the current user prompt and append the assistant generation header.

        The resulting text follows a structure similar to:

        <|begin_of_text|><|start_header_id|>user<|end_header_id|>

        prompt_text<|eot_id|><|start_header_id|>assistant<|end_header_id|>

        ``add_generation_prompt=True`` stops the template at the beginning of the
        assistant turn. The fixed output prefix and target answer are appended
        manually afterward.
        """
        messages = [
            {"role": "user", "content": prompt_text}
        ]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        return tokenizer.encode(text, add_special_tokens=False)

    def _encode_user_message(content: str):
        """
        Encode a historical user message.

        The classification dataset normally has no conversation history, but
        this helper is retained for compatibility with historical examples.
        """
        messages = [
            {"role": "user", "content": content}
        ]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )

        return tokenizer.encode(text, add_special_tokens=False)

    def _encode_assistant_message(content: str):
        """
        Encode a historical assistant message.

        The classification dataset normally has no conversation history, but
        this helper is retained for compatibility with historical examples.
        """
        messages = [
            {"role": "assistant", "content": content}
        ]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )

        return tokenizer.encode(text, add_special_tokens=False)

    fixed_prefix_tokens = tokenizer.encode(FIXED_PREFIX_TEXT, add_special_tokens=False)

    # Llama 3.1 Instruct uses <|eot_id|> to mark the end of a conversation turn
    eot_token_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if eot_token_id is None or eot_token_id == tokenizer.unk_token_id:
        eot_token_id = tokenizer.eos_token_id

    all_data = []
    skip_data_number = 0

    with open(data_path, "r", encoding="utf-8") as fh:
        for line in tqdm(fh, desc=f"Processing {data_path}"):
            line = line.strip()
            if not line:
                continue

            sample = json.loads(line)
            history = sample.get("history", [])
            current = sample

            input_ids = []
            labels = []
            skip_flag = False

            # =========================
            # Historical conversation turns
            # Preserve the original loss-masking strategy:
            # - Historical user messages are excluded from the loss.
            # - Historical assistant messages are included in the loss.
            # Most classification samples have no history, so this block is
            # normally inactive.
            # =========================
            for chat in history:
                q_text = str(chat.get("instruction", "")) + str(chat.get("input", ""))
                a_text = str(chat.get("output", ""))

                q_tokens = _encode_user_message(q_text)
                a_tokens = _encode_assistant_message(a_text)

                input_ids.extend(q_tokens)
                labels.extend([-100] * len(q_tokens))

                input_ids.extend(a_tokens)
                labels.extend(a_tokens)

            # =========================
            # Current user input
            # =========================
            prompt_text = str(current.get("instruction", "")) + str(current.get("input", ""))
            prompt_tokens = _encode_user_prompt(prompt_text)

            # Classification outputs are short, so reserve 128 tokens for the target
            reserve_for_tgt = 128
            effective_max_src = min(max_src_len, max_len - reserve_for_tgt)

            if effective_max_src < 32:
                effective_max_src = max(32, min(max_src_len, max_len))

            if len(prompt_tokens) > effective_max_src:
                # Keep the final tokens because the title and abstract often appear near the end
                prompt_tokens = prompt_tokens[-effective_max_src:]
                skip_flag = True

            # =========================
            # Prompt and fixed output prefix
            # Both components are excluded from the training loss
            # =========================
            input_ids.extend(prompt_tokens + fixed_prefix_tokens)
            labels.extend([-100] * (len(prompt_tokens) + len(fixed_prefix_tokens)))

            # =========================
            # Current output: compute the loss only on the answer body
            # =========================
            body_text = _extract_body(current.get("output", "None"))
            output_tokens = tokenizer.encode(body_text, add_special_tokens=False)
            output_tokens = output_tokens + [eot_token_id]

            # Truncate the target sequence to fit within max_len
            max_tgt_len = max_len - len(input_ids)

            if max_tgt_len <= 0:
                # The prompt already fills the sequence, leaving no room for the target
                if is_skip:
                    skip_data_number += 1
                    continue
                else:
                    all_data.append({
                        "input_ids": input_ids[:max_len],
                        "labels": labels[:max_len],
                        "attention_mask": [1] * min(len(input_ids), max_len)
                    })
                    continue

            if len(output_tokens) > max_tgt_len:
                output_tokens = output_tokens[:max_tgt_len]
                skip_flag = True

            input_ids.extend(output_tokens)
            labels.extend(output_tokens)

            # Final safety truncation
            if len(input_ids) > max_len:
                input_ids = input_ids[:max_len]
                labels = labels[:max_len]
                skip_flag = True

            assert len(input_ids) == len(labels), "input_ids and labels must have the same length"

            attention_mask = [1] * len(input_ids)

            if is_skip and skip_flag:
                skip_data_number += 1
                continue

            all_data.append({
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": attention_mask
            })

    print(f"Processing complete. Skipped {skip_data_number} overlength samples (is_skip={is_skip}).")
    return Dataset.from_list(all_data)


class DataCollator(object):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pad_token_id = self.tokenizer.pad_token_id

    def __call__(self, batch):
        lengths = [len(x["input_ids"]) for x in batch]
        batch_max_len = max(lengths)

        input_ids_batch, labels_batch, attention_mask_batch = [], [], []

        for x in batch:
            input_ids = x["input_ids"]
            labels = x["labels"]
            attention_mask = x.get("attention_mask", [1] * len(input_ids))

            padding_len = batch_max_len - len(input_ids)

            input_ids = input_ids + [self.pad_token_id] * padding_len
            labels = labels + [-100] * padding_len
            attention_mask = attention_mask + [0] * padding_len

            input_ids_batch.append(input_ids)
            labels_batch.append(labels)
            attention_mask_batch.append(attention_mask)

        return {
            "input_ids": torch.tensor(input_ids_batch, dtype=torch.long),
            "labels": torch.tensor(labels_batch, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask_batch, dtype=torch.long),
        }


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(metadata={"help": "Hugging Face model identifier or local model path"})
    chat_template_format: Optional[str] = field(default="none", metadata={"help": "Chat template format retained for configuration compatibility"})

    lora_alpha: Optional[int] = field(default=16, metadata={"help": "LoRA scaling factor"})
    lora_r: Optional[int] = field(default=64, metadata={"help": "LoRA rank"})
    lora_dropout: Optional[float] = field(default=0.1, metadata={"help": "LoRA dropout probability"})
    lora_target_modules: Optional[str] = field(
        default="q_proj,k_proj,v_proj,o_proj,down_proj,up_proj,gate_proj",
        metadata={"help": "Comma-separated LoRA target module names"},
    )

    use_nested_quant: Optional[bool] = field(default=False, metadata={"help": "Enable nested/double quantization"})
    bnb_4bit_compute_dtype: Optional[str] = field(default="float16", metadata={"help": "Computation dtype used for 4-bit quantization"})
    bnb_4bit_quant_storage_dtype: Optional[str] = field(default="float16", metadata={"help": "Storage dtype used for 4-bit quantization"})
    bnb_4bit_quant_type: Optional[str] = field(default="nf4", metadata={"help": "4-bit quantization type, such as nf4 or fp4"})

    use_flash_attn: Optional[bool] = field(default=False, metadata={"help": "Enable FlashAttention 2"})
    use_peft_lora: Optional[bool] = field(default=False, metadata={"help": "Enable parameter-efficient fine-tuning with LoRA"})
    use_8bit_quantization: Optional[bool] = field(default=False, metadata={"help": "Load the model with 8-bit quantization"})
    use_4bit_quantization: Optional[bool] = field(default=False, metadata={"help": "Load the model with 4-bit quantization"})
    use_reentrant: Optional[bool] = field(default=False, metadata={"help": "Retained for gradient-checkpointing configuration compatibility"})


@dataclass
class DataTrainingArguments:
    train_path: Optional[str] = field(metadata={"help": "Path to the JSONL training dataset"})
    test_path: Optional[str] = field(metadata={"help": "Path to the JSONL evaluation dataset"})

    packing: Optional[bool] = field(default=False, metadata={"help": "Pack multiple examples into a single sequence when supported"})
    dataset_text_field: str = field(default="text")

    # Retain compatibility with the previously used argument name: --max_seq_len
    max_seq_len: Optional[int] = field(default=2048, metadata={"help": "Maximum total sequence length"})

    # Retain compatibility with the previously used argument name: --max_src_length
    max_src_length: Optional[int] = field(default=1800, metadata={"help": "Maximum source/prompt length"})

    append_concat_token: Optional[bool] = field(default=False, metadata={"help": "Append a concatenation token during dataset preparation"})
    add_special_tokens: Optional[bool] = field(default=False, metadata={"help": "Add tokenizer special tokens during dataset preparation"})
    splits: Optional[str] = field(default="train,test", metadata={"help": "Comma-separated dataset split names"})


def main(model_args, data_args, training_args):
    set_seed(training_args.seed)

    compute_dtype = getattr(torch, model_args.bnb_4bit_compute_dtype)
    quant_storage_dtype = getattr(torch, model_args.bnb_4bit_quant_storage_dtype)

    # =========================
    # Quantization configuration
    # =========================
    if model_args.use_8bit_quantization:
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
    else:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=model_args.use_4bit_quantization,
            bnb_4bit_quant_type=model_args.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=model_args.use_nested_quant,
            bnb_4bit_quant_storage_dtype=quant_storage_dtype,
        )

    # =========================
    # Load the causal language model
    # =========================
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        quantization_config=bnb_config,
        trust_remote_code=True,
        attn_implementation="flash_attention_2" if model_args.use_flash_attn else "eager",
        torch_dtype=quant_storage_dtype or torch.float32,
    )

    model.config.use_cache = False

    # =========================
    # Load the tokenizer
    # =========================
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=True,
        use_fast=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    # Synchronize the model padding token ID with the tokenizer
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    # =========================
    # LoRA configuration
    # These target modules are compatible with Llama 3.1 8B Instruct
    # =========================
    peft_config = None

    if model_args.use_peft_lora:
        peft_config = LoraConfig(
            lora_alpha=model_args.lora_alpha,
            lora_dropout=model_args.lora_dropout,
            r=model_args.lora_r,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=model_args.lora_target_modules.split(",")
            if model_args.lora_target_modules != "all-linear"
            else model_args.lora_target_modules,
        )

    # =========================
    # Build the training and evaluation datasets
    # =========================
    max_len = int(data_args.max_seq_len)
    max_src_len = int(data_args.max_src_length)

    training_dataset = build_llama31_prompt_dataset(
        data_args.train_path,
        tokenizer,
        max_len,
        max_src_len,
        is_skip=False
    )

    test_dataset = build_llama31_prompt_dataset(
        data_args.test_path,
        tokenizer,
        max_len,
        max_src_len,
        is_skip=False
    )

    data_collator = DataCollator(tokenizer)

    # =========================
    # SFTConfig
    # =========================
    dict_args = training_args.to_dict()
    dict_args.pop("push_to_hub_token", None)

    args = SFTConfig(**dict_args)

    args.packing = data_args.packing
    args.dataset_kwargs = {
        "append_concat_token": data_args.append_concat_token,
        "add_special_tokens": data_args.add_special_tokens,
        "skip_prepare_dataset": True,
    }

    args.dataset_text_field = data_args.dataset_text_field
    args.max_seq_length = max_len
    args.label_names = ["labels"]

    # =========================
    # Trainer
    # =========================
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=training_dataset,
        eval_dataset=test_dataset,
        data_collator=data_collator,
        peft_config=peft_config,
    )

    if model_args.use_peft_lora:
        trainer.accelerator.print(f"{trainer.model}")
        try:
            trainer.model.print_trainable_parameters()
        except Exception:
            pass

    checkpoint = training_args.resume_from_checkpoint if training_args.resume_from_checkpoint else None

    trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model()


if __name__ == "__main__":
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))

    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1])
        )
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    main(model_args, data_args, training_args)