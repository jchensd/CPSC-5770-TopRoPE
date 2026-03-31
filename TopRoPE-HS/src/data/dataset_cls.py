"""Classification dataset for Stage 1 (Yes/No) and Stage 2 (stance).

Supports optional TopRoPE tree features for attention bias injection.
"""

import json
import torch
from torch.utils.data import Dataset

from src.data.tree_utils import build_comment_pair_features


STAGE2_LABEL2ID = {"support": 0, "deny": 1, "query": 2, "comment": 3}
STAGE1_LABEL2ID = {"Yes": 0, "No": 1}
PHEME9_LABEL2ID = {"non-rumour": 0, "rumour": 1}


class ClassificationDataset(Dataset):
    """
    Dataset for classification-head approach.

    Stage 1 (mode="stage1"): 2-class Yes/No
    Stage 1 (mode="stage1_14cls"): 14-class (7 tasks × Yes/No)
    Stage 2 (mode="stage2"): 4-class stance
    """

    def __init__(self, jsonl_path, tokenizer, max_length=2048, mode="stage2", include_tree_features=False):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mode = mode
        self.include_tree_features = include_tree_features

        if mode == "stage1_14cls":
            self.label2id = None
        elif mode == "stage1":
            self.label2id = STAGE1_LABEL2ID
        elif mode == "pheme9":
            self.label2id = PHEME9_LABEL2ID
        else:
            self.label2id = STAGE2_LABEL2ID

        # Get special token IDs for comment boundary detection
        self.root_tok_id = tokenizer.convert_tokens_to_ids("<ROOT>")
        self.post_tok_id = tokenizer.convert_tokens_to_ids("<POST>")
        self.eoc_tok_id = tokenizer.convert_tokens_to_ids("<EOC>")

        self.examples = []
        with open(jsonl_path) as f:
            for line in f:
                ex = json.loads(line)
                if mode == "stage1_14cls":
                    label_id = ex.get("label_14cls")
                    if label_id is None:
                        continue
                    self.examples.append((ex, label_id))
                elif mode == "stage1":
                    label = ex.get("answer")
                    if label not in self.label2id:
                        continue
                    self.examples.append((ex, self.label2id[label]))
                else:
                    label = ex.get("label")
                    if label not in self.label2id:
                        continue
                    self.examples.append((ex, self.label2id[label]))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex, label_id = self.examples[idx]

        if self.mode in ("stage1", "stage1_14cls"):
            text = f"{ex['serialized_thread']} Question: {ex['question']}"
        else:
            text = ex["serialized_text"]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )

        input_ids = encoding["input_ids"]
        item = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(encoding["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(label_id, dtype=torch.long),
        }

        if self.include_tree_features:
            tree_data = self._build_tree_features(ex, input_ids)
            item.update(tree_data)

        return item

    def _build_tree_features(self, ex, input_ids):
        """Build token-to-comment mapping and comment-pair features for TopRoPE."""
        # Get tree structure from example
        if self.mode in ("stage1", "stage1_14cls"):
            # Structural tasks store post_lookup in the thread data
            # We need to reconstruct from the serialized thread info
            parent_lookup = ex.get("parent_lookup", {})
            depth_lookup = ex.get("depth_lookup", {})
            chrono_rank_lookup = ex.get("chrono_rank_lookup", {})
            visible_post_ids = ex.get("visible_post_ids", [])
        else:
            parent_lookup = ex.get("parent_lookup", {})
            depth_lookup = ex.get("depth_lookup", {})
            chrono_rank_lookup = ex.get("chrono_rank_lookup", {})
            visible_post_ids = ex.get("visible_post_ids", [])

        # Map tokens to comment indices using <ROOT>/<POST> and <EOC> boundaries
        seq_len = len(input_ids)
        token_comment_indices = torch.full((seq_len,), -1, dtype=torch.long)

        comment_idx = -1
        in_comment = False
        for t in range(seq_len):
            tok = input_ids[t]
            if tok == self.root_tok_id or tok == self.post_tok_id:
                comment_idx += 1
                in_comment = True
                continue
            elif tok == self.eoc_tok_id:
                in_comment = False
                continue
            if in_comment and comment_idx < len(visible_post_ids):
                token_comment_indices[t] = comment_idx

        # Build comment-pair features
        num_comments = len(visible_post_ids)
        if num_comments > 0 and parent_lookup:
            tree_dist_buckets, dir_ids, order_gaps = build_comment_pair_features(
                visible_post_ids, parent_lookup, depth_lookup, chrono_rank_lookup
            )
        else:
            tree_dist_buckets = torch.zeros(1, 1, dtype=torch.long)
            dir_ids = torch.zeros(1, 1, dtype=torch.long)
            order_gaps = torch.zeros(1, 1, dtype=torch.long)
            num_comments = 1

        return {
            "token_comment_indices": token_comment_indices,
            "comment_tree_distance_buckets": tree_dist_buckets,
            "comment_direction_ids": dir_ids,
            "comment_order_gap_buckets": order_gaps,
            "num_comments": num_comments,
        }


def collate_fn_cls(batch):
    """Collate with right-padding. Handles optional tree features."""
    has_tree = "token_comment_indices" in batch[0]

    max_len = max(len(b["input_ids"]) for b in batch)
    input_ids = []
    attention_mask = []
    labels = []

    for b in batch:
        pad_len = max_len - len(b["input_ids"])
        input_ids.append(torch.cat([b["input_ids"], torch.zeros(pad_len, dtype=torch.long)]))
        attention_mask.append(torch.cat([b["attention_mask"], torch.zeros(pad_len, dtype=torch.long)]))
        labels.append(b["labels"])

    result = {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(attention_mask),
        "labels": torch.stack(labels),
    }

    if has_tree:
        B = len(batch)
        # Pad token_comment_indices
        tci = []
        for b in batch:
            pad_len = max_len - len(b["token_comment_indices"])
            tci.append(torch.cat([b["token_comment_indices"], torch.full((pad_len,), -1, dtype=torch.long)]))
        result["token_comment_indices"] = torch.stack(tci)

        # Pad comment-pair matrices
        max_comments = max(b["num_comments"] for b in batch)
        comment_tree_dist = torch.zeros(B, max_comments, max_comments, dtype=torch.long)
        comment_dir = torch.zeros(B, max_comments, max_comments, dtype=torch.long)
        comment_order = torch.zeros(B, max_comments, max_comments, dtype=torch.long)

        for i, b in enumerate(batch):
            nc = b["num_comments"]
            comment_tree_dist[i, :nc, :nc] = b["comment_tree_distance_buckets"]
            comment_dir[i, :nc, :nc] = b["comment_direction_ids"]
            comment_order[i, :nc, :nc] = b["comment_order_gap_buckets"]

        result["comment_tree_distance_buckets"] = comment_tree_dist
        result["comment_direction_ids"] = comment_dir
        result["comment_order_gap_buckets"] = comment_order

    return result
