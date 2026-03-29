# LLM Fine-Tuning: Experimental Design & Implementation Plan

## 1. Baselines & Experimental Design

### Overview

| # | Setup | Base Model | Topology Method | Purpose |
|---|-------|-----------|----------------|---------|
| 1 | TreeTop + Gemini | Gemini (API) | Input-level serialization | Reproduce published SOTA |
| 2 | TreeTop + LLaMA 3 (topology + task-specific) | LLaMA 3 8B | Input-level serialization | Control for model choice |
| 3 | LLaMA 3 (flat text) | LLaMA 3 8B | None | Lower bound baseline |
| 4 | LLaMA 3 + TopRoPE | LLaMA 3 8B | Attention-level bias | **Our contribution** |
| 5 | Graph models (Bi-GCN / RvNN) | N/A | Graph neural network | Non-LLM topology baseline |

### Comparisons & What They Prove

#### Primary comparisons (all against Baseline 4)

| Comparison | Research Question | Expected Outcome |
|---|---|---|
| 4 vs 3 | Does topology at the attention level help at all? | TopRoPE should significantly outperform flat text |
| 4 vs 2 | Does attention-level encoding beat input-level encoding? | **Core claim** — TopRoPE should outperform TreeTop on same base model |
| 4 vs 1 | Does our method beat published SOTA even with a different base model? | TopRoPE + LLaMA 3 should match or beat TreeTop + Gemini |
| 4 vs 5 | Does LLM + TopRoPE beat purpose-built graph models? | Shows our method outperforms non-LLM topology-aware approaches |

#### Secondary comparisons (among existing baselines)

| Comparison | Research Question |
|---|---|
| 2 vs 1 | Is TreeTop's performance Gemini-specific, or does it transfer to LLaMA 3? |
| 2 vs 3 | Does input-level topology serialization help vs. no topology? (validates that topology matters) |
| 3 vs 5 | Does a strong LLM with no topology still beat graph models that have topology? |

#### Ablations (if time permits)

Strip components from TopRoPE one at a time to show each tree primitive contributes:
- Remove tree distance bias
- Remove ancestor relation flag
- Remove chronological order gap
- Remove per-head learned gating λ^(ℓ,h)

### Baseline Details

**Baseline 1: TreeTop + Gemini**
- Replicate Arora et al. (2024) using Gemini fine-tuning API
- Topology info is serialized into the prompt (e.g., "[depth=3, parent=comment_5] ...")

**Baseline 2: TreeTop + LLaMA 3**
- Same input serialization strategy as TreeTop, but on LLaMA 3 8B
- Fine-tune with LoRA (same setup as Baseline 4 for fair comparison)
- Isolates the effect of *where* topology is encoded (input vs. attention)

**Baseline 3: LLaMA 3 (flat text, no topology)**
- Fine-tune LLaMA 3 8B with LoRA on r/GriefSupport data
- Threads are flattened chronologically as plain text, no tree metadata
- Establishes what the LLM can learn from content alone

**Baseline 4: LLaMA 3 + TopRoPE (ours)**
- Fine-tune LLaMA 3 8B with LoRA + TopRoPE structural bias
- Standard RoPE handles token-level position
- Learned bias b^(h)_thread injected into attention scores before softmax
- Trained parameters: LoRA adapters + bias tables + gating scalars

**Baseline 5: Graph models**
- Cite existing published numbers where possible (Bi-GCN, RvNN, HDSE)
- Reimplement only if results on r/GriefSupport are not available in literature

### Evaluation

- **Metrics:** AUC-ROC, F1
- **Stratification:** By tree depth and branch type
- **Special test:** Early detection — predict outcomes with partial thread (before full topology revealed)
- **Dataset:** r/GriefSupport (87K submissions, 476K comments)

---

## 2. Implementation Plan

### Phase 0: Environment Setup
- Install dependencies: `transformers`, `peft`, `trl`, `datasets`, `torch`
- Get HuggingFace access to `meta-llama/Meta-Llama-3-8B` (accept license, `huggingface-cli login`)
- Verify GPU access (A100 or L4 is sufficient for LoRA fine-tuning)

### Phase 1: Data Pipeline
- Flatten r/GriefSupport threads chronologically into token sequences
- For each thread, precompute tree primitives for every comment pair:
  - Tree distance (via LCA)
  - Ancestor relation flag (is one an ancestor of the other?)
  - Chronological order gap
  - Direction type (parent→child, sibling, etc.)
- Bucket large numeric features (T5-style log bucketing)
- Build structural bias matrices from these primitives
- Format data for HuggingFace `datasets`:
  - Baseline 2: serialize topology into prompt text
  - Baseline 3: flat text only
  - Baseline 4: flat text + precomputed bias matrices as extra inputs
- Create train/val/test splits

### Phase 2: Baseline 3 — Vanilla LLaMA 3 Fine-Tune (start here)
The simplest baseline. Gets the full pipeline working end-to-end.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

model_id = "meta-llama/Meta-Llama-3-8B"
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="bfloat16", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_id)

lora_config = LoraConfig(
    r=16, lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)

trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    args=SFTConfig(output_dir="./baseline3_output", ...),
)
trainer.train()
```

### Phase 3: Baseline 2 — TreeTop on LLaMA 3
- Same pipeline as Phase 2, but prepend topology metadata to each comment in the prompt
- E.g., `"[depth=3, parent=c5, siblings=2] Actually I think..."` before each comment
- Same LoRA config, same training setup — only data formatting changes

### Phase 4: Baseline 4 — TopRoPE (Our Method)
The core contribution. Requires modifying the attention mechanism.

**Step 1: Understand LLaMA 3 attention**
- Read `transformers/models/llama/modeling_llama.py`, specifically `LlamaAttention`
- Identify where `apply_rotary_pos_emb(q, k, cos, sin)` is called
- Identify where `attn_weights = torch.matmul(query, key.transpose(-2, -1))` happens

**Step 2: Implement TopRoPE bias injection**
- Create a `TopRoPEBias` module with learnable parameters:
  - `b_thread`: bias table of shape `(num_heads, num_buckets, num_relation_types)`
  - `lambda_gate`: per-layer, per-head scalar of shape `(num_layers, num_heads)`
- In the attention forward pass, after Q·K^T and before softmax:
  ```
  attn_weights = Q_rope @ K_rope.T / sqrt(d_h)
  attn_weights += lambda_gate[layer, head] * bias_matrix  # <-- TopRoPE injection
  attn_weights += causal_mask
  attn_weights = softmax(attn_weights)
  ```

**Step 3: Subclass LlamaAttention**
- Override the forward method to inject the bias
- Register `TopRoPEBias` parameters so they're trainable alongside LoRA
- Pass precomputed structural bias matrices through the model's forward call

**Step 4: Train**
- LoRA adapters train the base model capacity
- TopRoPE bias tables + gating scalars train the topology awareness
- Same optimizer/scheduler as Baseline 3 for fair comparison

### Phase 5: Baseline 1 — TreeTop + Gemini
- Use Gemini fine-tuning API (or in-context learning, depending on original paper)
- Format data with TreeTop serialization
- Run evaluation on same test set

### Phase 6: Evaluation & Analysis
- Run all baselines on test set
- Compute AUC-ROC, F1 overall and stratified by tree depth/branch type
- Run early detection experiments (truncate threads at different timestamps)
- Run ablations on TopRoPE components if time permits
- Statistical significance tests (paired bootstrap or McNemar's)

---

## 3. Where nanochat-master Helps and Doesn't

### Useful as reference

| What | Where in nanochat | Why useful |
|---|---|---|
| RoPE implementation | `nanochat/gpt.py` (rotation matrices, `apply_rotary_pos_emb`) | Understand the exact mechanics you're extending |
| Attention forward pass | `nanochat/gpt.py` (`Attention` class) | See how Q/K rotation + attention scores work end-to-end |
| Causal masking | `nanochat/gpt.py` | Reference for how masking is applied before softmax |
| SFT on conversations | `scripts/chat_sft.py` | Loss masking on specific turns, conversation formatting |
| Training loop structure | `scripts/base_train.py` | Clean example of LR scheduling, gradient accumulation, eval loops |

### Not applicable to our project

| nanochat does | We need instead | Why |
|---|---|---|
| Trains from scratch (random init) | Fine-tune pretrained LLaMA 3 | We leverage existing language knowledge, not training a new LM |
| Full parameter training | LoRA / PEFT | We can't afford full fine-tune of 8B params; also better for controlled experiments |
| MuonAdamW optimizer | AdamW (standard for LoRA) | Muon is designed for from-scratch training; LoRA fine-tuning uses standard AdamW |
| 8xH100 requirement | Single A100/L4 sufficient | LoRA + bfloat16 fits in ~20GB VRAM |
| Flat sequential text input | Tree-structured thread input with structural bias matrices | Our data has topology; nanochat has no concept of this |
| Custom tokenizer (BPE from scratch) | LLaMA 3 tokenizer (already trained) | We use the pretrained model's tokenizer |
| Custom model architecture | HuggingFace LLaMA 3 with attention modification | We modify an existing architecture, not build a new one |

### For Jingyi

> nanochat is valuable as a **reference implementation** for understanding RoPE mechanics and clean training code. However, our project fine-tunes a pretrained LLM (not training from scratch), uses LoRA (not full parameter training), and requires tree-structured attention biases (not flat sequential input). We use HuggingFace `transformers` + `peft` as our primary framework, with nanochat as a reference for the attention/RoPE internals we're modifying.
