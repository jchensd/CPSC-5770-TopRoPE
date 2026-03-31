"""
Classification-head experiment runner for all three experiments.

Stage 1: 2-class head (Yes/No) for structural tasks
Stage 2: 4-class head (support/deny/query/comment) for RumourEval

Transfer: LoRA adapters + TopRoPE bias carry over; classification head re-initialized.

Usage:
    # Exp 1: Baseline 3 (flat text)
    python scripts/run_experiment_cls.py --config configs/cls_exp1_baseline3.yaml

    # Exp 2: Baseline 2 (TreeTop serialization)
    python scripts/run_experiment_cls.py --config configs/cls_exp2_baseline2.yaml

    # Exp 3a: Stage 1 (structural pre-training)
    python scripts/run_experiment_cls.py --config configs/cls_exp3a_stage1.yaml

    # Exp 3b: Stage 2 with Stage 1 checkpoint
    python scripts/run_experiment_cls.py --config configs/cls_exp3b_stage2.yaml --stage1_dir outputs/cls_exp3a_stage1_seed42
"""

import argparse
import json
import os
import sys
import random

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_cls import ClassificationDataset, collate_fn_cls
from src.training.trainer_cls import train_classification
from src.model.toprope_bias import TopRoPEBias


SPECIAL_TOKENS = [
    "<THREAD>", "<TWITTER>", "<REDDIT>", "<ROOT>", "<POST>",
    "<EOC>", "<TARGET_START>", "<TARGET_END>", "<ASK_STANCE>",
    "<URL>", "<USER>", "<EMPTY_POST>",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_tokenizer_and_model(model_name, num_labels, lora_r, lora_alpha, lora_dropout, load_in_8bit):
    """Build tokenizer + LlamaForSequenceClassification + LoRA with dedicated PAD token."""
    from transformers import AutoTokenizer, LlamaForSequenceClassification
    from peft import LoraConfig, get_peft_model, TaskType

    # Tokenizer with dedicated PAD
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.add_special_tokens({
        "additional_special_tokens": SPECIAL_TOKENS,
        "pad_token": "<PAD>",
    })
    tokenizer.padding_side = "right"

    # Model
    model_kwargs = {
        "num_labels": num_labels,
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "eager",
    }
    if load_in_8bit:
        model_kwargs["load_in_8bit"] = True
        model_kwargs.pop("torch_dtype")

    model = LlamaForSequenceClassification.from_pretrained(model_name, **model_kwargs)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.resize_token_embeddings(len(tokenizer))

    # LoRA
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=lora_dropout,
        bias="none",
        task_type=TaskType.SEQ_CLS,
        modules_to_save=["score"],
    )
    model = get_peft_model(model, lora_config)
    model.gradient_checkpointing_enable()
    model.print_trainable_parameters()

    return tokenizer, model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--stage1_dir", type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    experiment = config.get("experiment", "exp1")
    mode = config.get("mode", "stage2")
    use_toprope = config.get("use_toprope", False)
    if mode == "stage1_14cls":
        num_labels = 14
    elif mode in ("stage1", "pheme9"):
        num_labels = 2
    else:
        num_labels = 4

    # Output directory
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = str(PROJECT_ROOT / "outputs" / f"{experiment}_seed{args.seed}")
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "config.yaml"), "w") as f:
        yaml.dump(config, f)

    # Build model
    model_name = config.get("model_name", "meta-llama/Meta-Llama-3-8B")
    stage1_dir = args.stage1_dir or config.get("stage1_dir")

    if stage1_dir:
        # Stage 2 with Stage 1 checkpoint:
        # Load base model with NEW 4-class head, then load Stage 1 LoRA adapters
        print(f"Building model with {num_labels} labels, loading Stage 1 LoRA from {stage1_dir}")
        tokenizer, model = build_tokenizer_and_model(
            model_name, num_labels,
            config.get("lora_r", 16), config.get("lora_alpha", 32),
            config.get("lora_dropout", 0.05), config.get("load_in_8bit", False),
        )
        # Load Stage 1 LoRA weights into the adapter layers (skip score head — different size)
        stage1_state = torch.load(os.path.join(stage1_dir, "best_model.pt"), map_location="cpu")
        current_state = model.state_dict()
        loaded = 0
        skipped = 0
        for key, value in stage1_state.items():
            if key in current_state and current_state[key].shape == value.shape:
                current_state[key] = value
                loaded += 1
            else:
                skipped += 1
        model.load_state_dict(current_state)
        print(f"Loaded {loaded} params from Stage 1, skipped {skipped} (shape mismatch / new head)")
    else:
        tokenizer, model = build_tokenizer_and_model(
            model_name, num_labels,
            config.get("lora_r", 16), config.get("lora_alpha", 32),
            config.get("lora_dropout", 0.05), config.get("load_in_8bit", False),
        )

    # TopRoPE bias
    toprope_bias = None
    if use_toprope:
        toprope_bias = TopRoPEBias(
            num_order_buckets=config.get("num_order_buckets", 8),
            num_tree_distance_buckets=config.get("num_tree_distance_buckets", 6),
            num_direction_types=config.get("num_direction_types", 4),
        ).to(device)
        if stage1_dir:
            bias_path = os.path.join(stage1_dir, "best_toprope_bias.pt")
            if os.path.exists(bias_path):
                toprope_bias.load_state_dict(torch.load(bias_path, map_location=device))
                print(f"Loaded Stage 1 TopRoPE bias from {bias_path}")

    model = model.to(device)

    # Datasets
    data_dir = PROJECT_ROOT / config.get("data_dir", "data/processed")
    max_length = config.get("max_length", 2048)
    batch_size = config.get("batch_size", 4)

    train_dataset = ClassificationDataset(
        data_dir / "train.jsonl", tokenizer, max_length=max_length, mode=mode,
        include_tree_features=use_toprope,
    )
    dev_dataset = ClassificationDataset(
        data_dir / "dev.jsonl", tokenizer, max_length=max_length, mode=mode,
        include_tree_features=use_toprope,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn_cls, num_workers=2, pin_memory=True
    )
    dev_loader = DataLoader(
        dev_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn_cls, num_workers=2, pin_memory=True
    )

    print(f"Experiment: {experiment} | Mode: {mode} | Labels: {num_labels} | TopRoPE: {use_toprope}")
    print(f"Train: {len(train_dataset)} | Dev: {len(dev_dataset)} | Max length: {max_length}")

    # Class weights
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path) as f:
            manifest = json.load(f)
        config["class_weights"] = manifest.get("class_weights_list", None)
    else:
        config["class_weights"] = None

    # Train
    summary = train_classification(
        model=model,
        train_loader=train_loader,
        dev_loader=dev_loader,
        config=config,
        device=device,
        num_labels=num_labels,
        mode=mode,
        toprope_bias=toprope_bias,
        output_dir=output_dir,
    )

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()
