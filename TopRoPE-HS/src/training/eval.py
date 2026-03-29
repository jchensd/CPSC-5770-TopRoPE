"""Evaluation utilities for stance classification."""

import torch
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix


LABEL_NAMES = ["support", "deny", "query", "comment"]


@torch.no_grad()
def evaluate(model, dataloader, device, is_baseline4=False):
    """
    Run evaluation and return metrics dict.

    Returns:
        dict with accuracy, macro_f1, per_class_f1, confusion_matrix
    """
    model.eval()
    all_preds = []
    all_labels = []

    for batch in dataloader:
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

        preds = outputs.logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Compute metrics
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    per_class_f1 = f1_score(all_labels, all_preds, average=None, labels=[0, 1, 2, 3])
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2, 3])

    per_class_dict = {LABEL_NAMES[i]: float(per_class_f1[i]) for i in range(4)}

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "per_class_f1": per_class_dict,
        "confusion_matrix": cm.tolist(),
    }
