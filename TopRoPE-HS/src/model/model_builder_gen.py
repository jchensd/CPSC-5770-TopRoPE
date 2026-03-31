"""Model construction for generative fine-tuning (all experiments)."""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType

SPECIAL_TOKENS = [
    "<THREAD>", "<TWITTER>", "<REDDIT>", "<ROOT>", "<POST>",
    "<EOC>", "<TARGET_START>", "<TARGET_END>", "<ASK_STANCE>",
    "<URL>", "<USER>", "<EMPTY_POST>", "<PAD>",
]


def build_tokenizer(model_name="meta-llama/Meta-Llama-3-8B"):
    """Load LLaMA 3 tokenizer and add special tokens."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.add_special_tokens({
        "additional_special_tokens": [t for t in SPECIAL_TOKENS if t != "<PAD>"],
        "pad_token": "<PAD>",
    })
    tokenizer.padding_side = "right"
    return tokenizer


def build_model(model_name="meta-llama/Meta-Llama-3-8B",
                tokenizer=None,
                lora_r=16, lora_alpha=32, lora_dropout=0.05,
                load_in_8bit=False):
    """Build LLaMA 3 + LoRA for causal LM (generative fine-tuning)."""
    model_kwargs = {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "eager",
    }
    if load_in_8bit:
        model_kwargs["load_in_8bit"] = True
        model_kwargs.pop("torch_dtype")

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    if tokenizer is not None:
        model.resize_token_embeddings(len(tokenizer))
        model.config.pad_token_id = tokenizer.pad_token_id

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.gradient_checkpointing_enable()
    model.print_trainable_parameters()

    return model
