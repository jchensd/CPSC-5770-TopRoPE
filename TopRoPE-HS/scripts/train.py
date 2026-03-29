"""
Main training entrypoint for Baseline 3 and Baseline 4.

Usage:
    python scripts/train.py --config configs/baseline3.yaml --seed 42
    python scripts/train.py --config configs/baseline4.yaml --seed 42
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

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model.model_builder import build_baseline3_model, build_tokenizer
from src.model.toprope_bias import TopRoPEBias, TopRoPELlamaClassifier
from src.data.dataset import RumourEvalDataset, collate_fn_baseline3, collate_fn_baseline4
from src.training.trainer import train


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    baseline = config.get("baseline", "baseline3")
    is_baseline4 = baseline == "baseline4"

    # Output directory
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = str(PROJECT_ROOT / "outputs" / f"{baseline}_seed{args.seed}")
    os.makedirs(output_dir, exist_ok=True)

    # Save config
    with open(os.path.join(output_dir, "config.yaml"), "w") as f:
        yaml.dump(config, f)

    # Build model and tokenizer
    model_name = config.get("model_name", "meta-llama/Meta-Llama-3-8B")
    model, tokenizer = build_baseline3_model(
        model_name=model_name,
        lora_r=config.get("lora_r", 16),
        lora_alpha=config.get("lora_alpha", 32),
        lora_dropout=config.get("lora_dropout", 0.05),
        load_in_8bit=config.get("load_in_8bit", False),
    )

    # Wrap with TopRoPE for Baseline 4
    toprope_bias = None
    if is_baseline4:
        toprope_bias = TopRoPEBias(
            num_order_buckets=config.get("num_order_buckets", 8),
            num_tree_distance_buckets=config.get("num_tree_distance_buckets", 6),
            num_direction_types=config.get("num_direction_types", 4),
        ).to(device)
        model = TopRoPELlamaClassifier(model, toprope_bias).to(device)
    else:
        model = model.to(device)

    # Build datasets (data_dir configurable for Baseline 2 vs 3)
    data_dir = PROJECT_ROOT / config.get("data_dir", "data/processed")
    max_length = config.get("max_length", 2048)

    train_dataset = RumourEvalDataset(
        data_dir / "train.jsonl", tokenizer, max_length=max_length,
        include_tree_features=is_baseline4
    )
    dev_dataset = RumourEvalDataset(
        data_dir / "dev.jsonl", tokenizer, max_length=max_length,
        include_tree_features=is_baseline4
    )

    collate_fn = collate_fn_baseline4 if is_baseline4 else collate_fn_baseline3
    batch_size = config.get("batch_size", 4)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=2, pin_memory=True
    )
    dev_loader = DataLoader(
        dev_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=2, pin_memory=True
    )

    print(f"Train: {len(train_dataset)} examples, Dev: {len(dev_dataset)} examples")
    print(f"Baseline: {baseline}, Max length: {max_length}")

    # Load manifest for class weights
    with open(data_dir / "manifest.json") as f:
        manifest = json.load(f)
    config["class_weights"] = manifest["class_weights_list"]

    # Train
    summary = train(
        model=model,
        train_loader=train_loader,
        dev_loader=dev_loader,
        config=config,
        device=device,
        is_baseline4=is_baseline4,
        toprope_bias=toprope_bias,
        output_dir=output_dir,
    )

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()
