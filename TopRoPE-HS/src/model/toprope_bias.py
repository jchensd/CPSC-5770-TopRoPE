"""TopRoPE structural attention bias module."""

import torch
import torch.nn as nn


class TopRoPEBias(nn.Module):
    """
    Learnable structural bias for tree-structured conversations.

    Computes an additive bias for each token pair based on:
    - Tree distance between their comments (bucketed)
    - Direction type (same/ancestor/descendant/unrelated)
    - Chronological order gap between their comments (bucketed)

    The bias is added to attention logits before softmax.
    """

    def __init__(self, num_order_buckets=8, num_tree_distance_buckets=6, num_direction_types=4):
        super().__init__()
        self.order_bias_table = nn.Parameter(torch.zeros(num_order_buckets))
        self.tree_distance_bias_table = nn.Parameter(torch.zeros(num_tree_distance_buckets))
        self.direction_bias_table = nn.Parameter(torch.zeros(num_direction_types))
        self.order_gate = nn.Parameter(torch.tensor(1.0))
        self.tree_gate = nn.Parameter(torch.tensor(1.0))

    def build_additive_mask(self, attention_mask_2d, token_comment_indices,
                            comment_tree_distance_buckets, comment_direction_ids,
                            comment_order_gap_buckets, dtype=torch.bfloat16):
        """
        Build a 4D additive attention mask combining causal mask, padding mask, and TopRoPE bias.

        Args:
            attention_mask_2d: [B, seq_len] binary padding mask (1=real, 0=pad)
            token_comment_indices: [B, seq_len] comment index per token (-1 for structural/pad)
            comment_tree_distance_buckets: [B, max_comments, max_comments] bucketed tree distances
            comment_direction_ids: [B, max_comments, max_comments] direction types
            comment_order_gap_buckets: [B, max_comments, max_comments] bucketed order gaps
            dtype: output dtype

        Returns:
            additive_mask: [B, 1, seq_len, seq_len] additive attention mask
        """
        B, seq_len = attention_mask_2d.shape
        device = attention_mask_2d.device

        # Start with causal mask: 0 for allowed, -inf for masked
        causal = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype),
            diagonal=1
        )  # [seq_len, seq_len]

        # Padding mask: -inf for pad tokens
        # pad_mask[b, i, j] = -inf if token j is padding
        pad_mask = (1.0 - attention_mask_2d.float()).unsqueeze(1) * float("-inf")  # [B, 1, seq_len]
        pad_mask = pad_mask.to(dtype)

        # Combine causal + padding into base mask [B, 1, seq_len, seq_len]
        base_mask = causal.unsqueeze(0).unsqueeze(0) + pad_mask.unsqueeze(2)  # broadcast

        # Build TopRoPE bias for token pairs
        # Map each token pair to their comment pair indices
        ci = token_comment_indices  # [B, seq_len]

        # Clamp to valid range for indexing (use 0 for -1 sentinel, mask out later)
        ci_clamped = ci.clamp(min=0)  # [B, seq_len]

        # Get comment indices for query (i) and key (j) dimensions
        ci_i = ci_clamped.unsqueeze(2).expand(-1, -1, seq_len)  # [B, seq_len, seq_len]
        ci_j = ci_clamped.unsqueeze(1).expand(-1, seq_len, -1)  # [B, seq_len, seq_len]

        # Gather comment-pair features using advanced indexing
        batch_idx = torch.arange(B, device=device).view(B, 1, 1).expand(-1, seq_len, seq_len)

        tree_dist_bucket_ij = comment_tree_distance_buckets[batch_idx, ci_i, ci_j]  # [B, seq_len, seq_len]
        dir_id_ij = comment_direction_ids[batch_idx, ci_i, ci_j]
        order_gap_bucket_ij = comment_order_gap_buckets[batch_idx, ci_i, ci_j]

        # Look up bias values from learned tables
        tree_dist_bias = self.tree_distance_bias_table[tree_dist_bucket_ij]  # [B, seq_len, seq_len]
        dir_bias = self.direction_bias_table[dir_id_ij]
        order_bias = self.order_bias_table[order_gap_bucket_ij]

        # Combine: tree_gate * (tree_dist + direction) + order_gate * order
        toprope_bias = (
            self.tree_gate * (tree_dist_bias + dir_bias) +
            self.order_gate * order_bias
        )

        # Zero out bias where either token is not mapped to a comment (sentinel = -1)
        valid_i = (ci >= 0).unsqueeze(2).expand(-1, -1, seq_len)  # [B, seq_len, seq_len]
        valid_j = (ci >= 0).unsqueeze(1).expand(-1, seq_len, -1)
        valid_mask = valid_i & valid_j
        toprope_bias = toprope_bias * valid_mask.float()

        # Add TopRoPE bias to base mask [B, 1, seq_len, seq_len]
        toprope_bias = toprope_bias.unsqueeze(1).to(dtype)
        final_mask = base_mask + toprope_bias

        return final_mask

    def get_bias_summary(self):
        """Return a dict summarizing current bias values (for logging)."""
        return {
            "order_gate": self.order_gate.item(),
            "tree_gate": self.tree_gate.item(),
            "order_bias_table": self.order_bias_table.detach().cpu().tolist(),
            "tree_distance_bias_table": self.tree_distance_bias_table.detach().cpu().tolist(),
            "direction_bias_table": self.direction_bias_table.detach().cpu().tolist(),
        }


class TopRoPELlamaClassifier(nn.Module):
    """Wrapper that combines a LoRA-adapted LlamaForSequenceClassification with TopRoPE bias."""

    def __init__(self, base_model, toprope_bias):
        super().__init__()
        self.base_model = base_model
        self.toprope_bias = toprope_bias

    def forward(self, input_ids, attention_mask, token_comment_indices,
                comment_tree_distance_buckets, comment_direction_ids,
                comment_order_gap_buckets, labels=None):
        # Build the full 4D additive attention mask with TopRoPE bias
        embed_dtype = self.base_model.get_input_embeddings().weight.dtype
        additive_mask = self.toprope_bias.build_additive_mask(
            attention_mask_2d=attention_mask,
            token_comment_indices=token_comment_indices,
            comment_tree_distance_buckets=comment_tree_distance_buckets,
            comment_direction_ids=comment_direction_ids,
            comment_order_gap_buckets=comment_order_gap_buckets,
            dtype=embed_dtype,
        )

        # Forward through the base model with the 4D mask
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=additive_mask,
        )
        return outputs

    def gradient_checkpointing_enable(self):
        self.base_model.gradient_checkpointing_enable()

    def print_trainable_parameters(self):
        self.base_model.print_trainable_parameters()
        toprope_params = sum(p.numel() for p in self.toprope_bias.parameters())
        print(f"TopRoPE bias parameters: {toprope_params}")
