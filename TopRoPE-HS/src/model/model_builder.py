"""Model construction for Baseline 3 and Baseline 4."""

import torch
from transformers import AutoTokenizer, LlamaForSequenceClassification
from peft import LoraConfig, get_peft_model, TaskType

# Special tokens to add to the tokenizer
SPECIAL_TOKENS = [
    "<THREAD>", "<TWITTER>", "<REDDIT>", "<ROOT>", "<POST>",
    "<EOC>", "<TARGET_START>", "<TARGET_END>", "<ASK_STANCE>",
    "<URL>", "<USER>", "<EMPTY_POST>",
]

LABEL2ID = {"support": 0, "deny": 1, "query": 2, "comment": 3}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def build_tokenizer(model_name="meta-llama/Meta-Llama-3-8B"):
    """Load LLaMA 3 tokenizer and add special tokens."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.add_special_tokens({
        "additional_special_tokens": SPECIAL_TOKENS
    })
    # Add a dedicated pad token (don't reuse eos_token — it confuses
    # LlamaForSequenceClassification's last-non-pad-token pooling)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<PAD>"})

    # Pad on the right for classification (last-token pooling)
    tokenizer.padding_side = "right"
    return tokenizer


def build_baseline3_model(model_name="meta-llama/Meta-Llama-3-8B",
                          lora_r=16, lora_alpha=32, lora_dropout=0.05,
                          load_in_8bit=False):
    """Build LLaMA 3 + LoRA for sequence classification (Baseline 3)."""
    tokenizer = build_tokenizer(model_name)

    # Load base model
    model_kwargs = {
        "num_labels": 4,
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "eager",  # required for 4D attention mask in Baseline 4
        "label2id": LABEL2ID,
        "id2label": ID2LABEL,
    }
    if load_in_8bit:
        model_kwargs["load_in_8bit"] = True
        model_kwargs.pop("torch_dtype")

    model = LlamaForSequenceClassification.from_pretrained(model_name, **model_kwargs)
    model.config.pad_token_id = tokenizer.pad_token_id

    # Resize embeddings for special tokens
    model.resize_token_embeddings(len(tokenizer))

    # Apply LoRA
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=lora_dropout,
        bias="none",
        task_type=TaskType.SEQ_CLS,
        modules_to_save=["score"],  # classification head stays fully trainable
    )
    model = get_peft_model(model, lora_config)

    # Enable gradient checkpointing for memory efficiency
    model.gradient_checkpointing_enable()

    print(f"Trainable parameters: {model.print_trainable_parameters()}")
    return model, tokenizer
