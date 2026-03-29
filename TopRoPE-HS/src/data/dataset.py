"""PyTorch Dataset and collation for RumourEval Task-A with optional TopRoPE features."""

import json
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from src.data.tree_utils import build_comment_pair_features


class RumourEvalDataset(Dataset):
    """Dataset for RumourEval Task-A stance classification."""

    def __init__(self, jsonl_path, tokenizer, max_length=2048, include_tree_features=False):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.include_tree_features = include_tree_features

        # Load examples
        self.examples = []
        with open(jsonl_path) as f:
            for line in f:
                ex = json.loads(line)
                if ex["label_id"] is not None:  # skip unlabeled test examples
                    self.examples.append(ex)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]

        # Tokenize
        encoding = self.tokenizer(
            ex["serialized_text"],
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )

        item = {
            "input_ids": torch.tensor(encoding["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoding["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(ex["label_id"], dtype=torch.long),
        }

        if self.include_tree_features:
            item.update(self._build_tree_features(ex, encoding["input_ids"]))

        return item

    def _build_tree_features(self, ex, input_ids):
        """Build token-to-comment mapping and comment-pair features for TopRoPE."""
        parent_lookup = ex["parent_lookup"]
        depth_lookup = ex["depth_lookup"]
        chrono_rank_lookup = ex["chrono_rank_lookup"]
        visible_post_ids = ex["visible_post_ids"]

        # Map each token to its comment index
        # We need to figure out which tokens belong to which comment
        # by re-tokenizing each post's segment
        token_comment_indices = self._map_tokens_to_comments(
            ex["serialized_text"], visible_post_ids, ex["target_post_id"], input_ids
        )

        # Token chrono ranks
        token_chrono_ranks = torch.zeros(len(input_ids), dtype=torch.long)
        for t, cidx in enumerate(token_comment_indices):
            if cidx >= 0 and cidx < len(visible_post_ids):
                pid = visible_post_ids[cidx]
                token_chrono_ranks[t] = chrono_rank_lookup.get(pid, 0)

        # Comment-pair features
        tree_dist_buckets, dir_ids, order_gaps = build_comment_pair_features(
            visible_post_ids, parent_lookup, depth_lookup, chrono_rank_lookup
        )

        return {
            "token_comment_indices": token_comment_indices,
            "token_chrono_ranks": token_chrono_ranks,
            "comment_tree_distance_buckets": tree_dist_buckets,
            "comment_direction_ids": dir_ids,
            "comment_order_gap_buckets": order_gaps,
            "num_comments": len(visible_post_ids),
        }

    def _map_tokens_to_comments(self, serialized_text, visible_post_ids, target_post_id, input_ids):
        """
        Map each token position to a comment index (0..N-1) or -1 for structural tokens.

        Strategy: tokenize each post's text fragment separately, then find their positions
        in the full token sequence by scanning for <ROOT>/<POST> and <EOC> token boundaries.
        """
        seq_len = len(input_ids)
        comment_indices = torch.full((seq_len,), -1, dtype=torch.long)

        # Find special token IDs
        root_id = self.tokenizer.convert_tokens_to_ids("<ROOT>")
        post_id_tok = self.tokenizer.convert_tokens_to_ids("<POST>")
        eoc_id = self.tokenizer.convert_tokens_to_ids("<EOC>")

        # Scan through tokens to find comment boundaries
        comment_idx = -1
        in_comment = False

        for t in range(seq_len):
            tok = input_ids[t]
            if tok == root_id or tok == post_id_tok:
                comment_idx += 1
                in_comment = True
                continue
            elif tok == eoc_id:
                in_comment = False
                continue

            if in_comment and comment_idx < len(visible_post_ids):
                comment_indices[t] = comment_idx

        return comment_indices


def collate_fn_baseline3(batch):
    """Collate function for Baseline 3 (no tree features)."""
    input_ids = pad_sequence(
        [item["input_ids"] for item in batch], batch_first=True, padding_value=0
    )
    attention_mask = pad_sequence(
        [item["attention_mask"] for item in batch], batch_first=True, padding_value=0
    )
    labels = torch.stack([item["labels"] for item in batch])

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def collate_fn_baseline4(batch):
    """Collate function for Baseline 4 (with TopRoPE tree features)."""
    # Pad basic tensors
    pad_val = 0
    input_ids = pad_sequence(
        [item["input_ids"] for item in batch], batch_first=True, padding_value=pad_val
    )
    attention_mask = pad_sequence(
        [item["attention_mask"] for item in batch], batch_first=True, padding_value=0
    )
    labels = torch.stack([item["labels"] for item in batch])

    # Pad token-level features
    token_comment_indices = pad_sequence(
        [item["token_comment_indices"] for item in batch], batch_first=True, padding_value=-1
    )
    token_chrono_ranks = pad_sequence(
        [item["token_chrono_ranks"] for item in batch], batch_first=True, padding_value=0
    )

    # Pad comment-pair matrices to max num_comments
    max_comments = max(item["num_comments"] for item in batch)
    B = len(batch)

    comment_tree_distance_buckets = torch.zeros(B, max_comments, max_comments, dtype=torch.long)
    comment_direction_ids = torch.zeros(B, max_comments, max_comments, dtype=torch.long)
    comment_order_gap_buckets = torch.zeros(B, max_comments, max_comments, dtype=torch.long)

    for i, item in enumerate(batch):
        nc = item["num_comments"]
        comment_tree_distance_buckets[i, :nc, :nc] = item["comment_tree_distance_buckets"]
        comment_direction_ids[i, :nc, :nc] = item["comment_direction_ids"]
        comment_order_gap_buckets[i, :nc, :nc] = item["comment_order_gap_buckets"]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "token_comment_indices": token_comment_indices,
        "token_chrono_ranks": token_chrono_ranks,
        "comment_tree_distance_buckets": comment_tree_distance_buckets,
        "comment_direction_ids": comment_direction_ids,
        "comment_order_gap_buckets": comment_order_gap_buckets,
    }
