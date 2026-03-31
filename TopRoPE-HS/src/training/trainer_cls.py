"""Classification-head training loop for all experiments.

Supports optional TopRoPE attention bias injection.
"""

import json
import time
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from sklearn.metrics import f1_score, accuracy_score


STAGE2_LABELS = ["support", "deny", "query", "comment"]
STAGE1_LABELS = ["Yes", "No"]
PHEME9_LABELS = ["non-rumour", "rumour"]
STAGE1_14CLS_LABELS = [
    "one_hop_Yes", "one_hop_No", "two_hop_Yes", "two_hop_No",
    "subtree_Yes", "subtree_No", "same_level_Yes", "same_level_No",
    "num_children_Yes", "num_children_No", "is_leaf_Yes", "is_leaf_No",
    "node_level_Yes", "node_level_No",
]


def _get_attention_mask(batch, toprope_bias, dtype):
    """
    Build the attention mask. If TopRoPE bias is provided and tree features
    are in the batch, build a 4D additive mask. Otherwise return 2D mask.
    """
    if toprope_bias is not None and "token_comment_indices" in batch:
        return toprope_bias.build_additive_mask(
            attention_mask_2d=batch["attention_mask"],
            token_comment_indices=batch["token_comment_indices"],
            comment_tree_distance_buckets=batch["comment_tree_distance_buckets"],
            comment_direction_ids=batch["comment_direction_ids"],
            comment_order_gap_buckets=batch["comment_order_gap_buckets"],
            dtype=dtype,
        )
    return batch["attention_mask"]


@torch.no_grad()
def evaluate_cls(model, dataloader, device, num_labels, mode="stage2", toprope_bias=None):
    """Evaluate classification model."""
    model.eval()
    if toprope_bias is not None:
        toprope_bias.eval()
    all_preds = []
    all_labels = []

    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")

        with torch.autocast("cuda", dtype=torch.bfloat16):
            attn_mask = _get_attention_mask(batch, toprope_bias, torch.bfloat16)
            outputs = model(input_ids=batch["input_ids"], attention_mask=attn_mask)

        preds = outputs.logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    if mode == "stage1_14cls":
        label_names = STAGE1_14CLS_LABELS
    elif mode == "stage1":
        label_names = STAGE1_LABELS
    elif mode == "pheme9":
        label_names = PHEME9_LABELS
    else:
        label_names = STAGE2_LABELS

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", labels=list(range(num_labels)))
    per_class = f1_score(all_labels, all_preds, average=None, labels=list(range(num_labels)))
    per_class_dict = {label_names[i]: float(per_class[i]) for i in range(num_labels)}

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "per_class_f1": per_class_dict,
    }


def train_classification(model, train_loader, dev_loader, config, device,
                         num_labels=4, mode="stage2", toprope_bias=None,
                         output_dir="outputs/run"):
    """Train classification model with weighted CE loss."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Loss
    class_weights = config.get("class_weights")
    if class_weights and len(class_weights) == num_labels:
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    else:
        criterion = nn.CrossEntropyLoss()

    # Optimizer — include TopRoPE params if present
    if toprope_bias is not None:
        toprope_params = list(toprope_bias.parameters())
        toprope_param_ids = {id(p) for p in toprope_params}
        base_params = [p for p in model.parameters() if p.requires_grad and id(p) not in toprope_param_ids]
        optimizer = torch.optim.AdamW([
            {"params": base_params, "lr": config.get("lr", 1e-4)},
            {"params": toprope_params, "lr": config.get("toprope_lr", 1e-3)},
        ], weight_decay=config.get("weight_decay", 0.01))
    else:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=config.get("lr", 1e-4),
            weight_decay=config.get("weight_decay", 0.01),
        )

    num_epochs = config.get("num_epochs", 10)
    grad_accum = config.get("gradient_accumulation_steps", 4)
    total_steps = (len(train_loader) // grad_accum) * num_epochs
    warmup_steps = int(total_steps * config.get("warmup_ratio", 0.1))

    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps
    )

    best_f1 = 0.0
    best_epoch = -1
    patience = config.get("patience", 5)
    patience_counter = 0
    history = []

    print(f"Training for {num_epochs} epochs, {len(train_loader)} batches/epoch, grad_accum={grad_accum}")
    print(f"TopRoPE: {'enabled' if toprope_bias is not None else 'disabled'}")

    for epoch in range(num_epochs):
        model.train()
        if toprope_bias is not None:
            toprope_bias.train()
        epoch_loss = 0.0
        num_batches = 0
        t0 = time.time()

        optimizer.zero_grad()
        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")

            with torch.autocast("cuda", dtype=torch.bfloat16):
                attn_mask = _get_attention_mask(batch, toprope_bias, torch.bfloat16)
                outputs = model(input_ids=batch["input_ids"], attention_mask=attn_mask)
                loss = criterion(outputs.logits, labels) / grad_accum

            loss.backward()
            epoch_loss += loss.item() * grad_accum
            num_batches += 1

            if (step + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.get("max_grad_norm", 1.0))
                if toprope_bias is not None:
                    torch.nn.utils.clip_grad_norm_(toprope_bias.parameters(), config.get("max_grad_norm", 1.0))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        if num_batches % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.get("max_grad_norm", 1.0))
            if toprope_bias is not None:
                torch.nn.utils.clip_grad_norm_(toprope_bias.parameters(), config.get("max_grad_norm", 1.0))
            optimizer.step()
            optimizer.zero_grad()

        avg_loss = epoch_loss / max(num_batches, 1)
        elapsed = time.time() - t0

        dev_metrics = evaluate_cls(model, dev_loader, device, num_labels, mode=mode, toprope_bias=toprope_bias)
        dev_f1 = dev_metrics["macro_f1"]

        bias_summary = None
        if toprope_bias is not None:
            bias_summary = toprope_bias.get_bias_summary()

        epoch_log = {
            "epoch": epoch + 1,
            "train_loss": avg_loss,
            "dev_accuracy": dev_metrics["accuracy"],
            "dev_macro_f1": dev_f1,
            "dev_per_class_f1": dev_metrics["per_class_f1"],
            "elapsed_seconds": elapsed,
        }
        if bias_summary:
            epoch_log["toprope_bias"] = bias_summary
        history.append(epoch_log)

        print(f"Epoch {epoch+1}/{num_epochs} | loss={avg_loss:.4f} | "
              f"dev_acc={dev_metrics['accuracy']:.4f} | dev_f1={dev_f1:.4f} | time={elapsed:.1f}s")
        print(f"  Per-class F1: {dev_metrics['per_class_f1']}")
        if bias_summary:
            print(f"  TopRoPE gates: order={bias_summary['order_gate']:.4f}, tree={bias_summary['tree_gate']:.4f}")

        if dev_f1 > best_f1:
            best_f1 = dev_f1
            best_epoch = epoch + 1
            patience_counter = 0
            torch.save(model.state_dict(), output_dir / "best_model.pt")
            if toprope_bias is not None:
                torch.save(toprope_bias.state_dict(), output_dir / "best_toprope_bias.pt")
            print(f"  -> New best! Saved to {output_dir}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    summary = {
        "best_epoch": best_epoch,
        "best_dev_macro_f1": best_f1,
        "config": config,
        "history": history,
    }
    with open(output_dir / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nTraining complete. Best dev macro-F1: {best_f1:.4f} at epoch {best_epoch}")
    return summary
