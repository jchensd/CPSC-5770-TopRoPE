"""Custom training loop for Baseline 3 and Baseline 4."""

import json
import time
import torch
import torch.nn as nn
from pathlib import Path

from src.training.eval import evaluate


def train(model, train_loader, dev_loader, config, device, is_baseline4=False,
          toprope_bias=None, output_dir="outputs/run"):
    """
    Train the model and return best dev metrics.

    Args:
        model: the model to train
        train_loader: training DataLoader
        dev_loader: dev DataLoader
        config: dict with training hyperparameters
        device: torch device
        is_baseline4: whether this is Baseline 4 (TopRoPE)
        toprope_bias: TopRoPE bias module (for logging, only when is_baseline4)
        output_dir: directory to save checkpoints and logs
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Loss with class weights
    class_weights = torch.tensor(config["class_weights"], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Optimizer with separate param groups for TopRoPE
    if is_baseline4 and toprope_bias is not None:
        toprope_params = list(toprope_bias.parameters())
        toprope_param_ids = {id(p) for p in toprope_params}
        base_params = [p for p in model.parameters() if p.requires_grad and id(p) not in toprope_param_ids]
        optimizer = torch.optim.AdamW([
            {"params": base_params, "lr": config.get("lr", 2e-5)},
            {"params": toprope_params, "lr": config.get("toprope_lr", 1e-3)},
        ], weight_decay=config.get("weight_decay", 0.01))
    else:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=config.get("lr", 2e-5),
            weight_decay=config.get("weight_decay", 0.01),
        )

    # Scheduler
    num_epochs = config.get("num_epochs", 10)
    grad_accum = config.get("gradient_accumulation_steps", 4)
    total_steps = (len(train_loader) // grad_accum) * num_epochs
    warmup_steps = int(total_steps * config.get("warmup_ratio", 0.1))

    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps
    )

    # Training loop
    best_f1 = 0.0
    best_epoch = -1
    patience = config.get("patience", 3)
    patience_counter = 0
    history = []

    print(f"Training for {num_epochs} epochs, {len(train_loader)} batches/epoch, grad_accum={grad_accum}")
    print(f"Total optimization steps: {total_steps}, warmup: {warmup_steps}")

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        t0 = time.time()

        optimizer.zero_grad()
        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            labels = batch.pop("labels")

            with torch.autocast("cuda", dtype=torch.bfloat16):
                if is_baseline4:
                    outputs = model(**batch)
                else:
                    outputs = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                    )
                loss = criterion(outputs.logits, labels)
                loss = loss / grad_accum

            loss.backward()
            epoch_loss += loss.item() * grad_accum
            num_batches += 1

            if (step + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.get("max_grad_norm", 1.0))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        # Handle remaining gradients
        if num_batches % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.get("max_grad_norm", 1.0))
            optimizer.step()
            optimizer.zero_grad()

        avg_loss = epoch_loss / num_batches
        elapsed = time.time() - t0

        # Evaluate
        dev_metrics = evaluate(model, dev_loader, device, is_baseline4=is_baseline4)
        dev_f1 = dev_metrics["macro_f1"]

        # Log TopRoPE bias if applicable
        bias_summary = None
        if is_baseline4 and toprope_bias is not None:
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
              f"dev_acc={dev_metrics['accuracy']:.4f} | dev_f1={dev_f1:.4f} | "
              f"time={elapsed:.1f}s")
        print(f"  Per-class F1: {dev_metrics['per_class_f1']}")
        if bias_summary:
            print(f"  TopRoPE gates: order={bias_summary['order_gate']:.4f}, tree={bias_summary['tree_gate']:.4f}")

        # Save best model
        if dev_f1 > best_f1:
            best_f1 = dev_f1
            best_epoch = epoch + 1
            patience_counter = 0
            torch.save(model.state_dict(), output_dir / "best_model.pt")
            print(f"  -> New best! Saved to {output_dir / 'best_model.pt'}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch+1} (patience={patience})")
                break

    # Save training history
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
