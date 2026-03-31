# LLM Fine-Tuning: Experimental Design & Implementation Plan

## 1. Baselines & Experimental Design

### Overview

| # | Setup | Base Model | Topology Method | Pre-training | Purpose |
|---|-------|-----------|----------------|-------------|---------|
| 1 | LLaMA 3 + LoRA (flat text) | LLaMA 3 8B | None | No | Lower bound baseline |
| 2 | LLaMA 3 + LoRA + TreeTop serialization | LLaMA 3 8B | Input-level serialization | No | Control for input-level topology |
| 3 | LLaMA 3 + LoRA + TreeTop serialization (two-stage) | LLaMA 3 8B | Input-level serialization | Yes (structural tasks) | TreeTop reproduction with pre-training |
| 4 | LLaMA 3 + LoRA + TopRoPE (two-stage) | LLaMA 3 8B | Attention-level bias | Yes (structural tasks) | **Our contribution** |
| 5 | Graph models (Bi-GCN / RvNN) | N/A | Graph neural network | N/A | Non-LLM topology baseline |

### Comparisons & What They Prove

#### Primary comparisons

| Comparison | Research Question | Expected Outcome |
|---|---|---|
| 1 vs 2 | Does topology in the prompt help at all? | TreeTop serialization should outperform flat text |
| 2 vs 3 | Does structural pre-training help? | Pre-training should improve over direct fine-tuning |
| 3 vs 4 | Does attention-level encoding beat input-level encoding? | **Core claim** — TopRoPE should outperform TreeTop |
| 4 vs 5 | Does LLM + TopRoPE beat purpose-built graph models? | Shows our method outperforms non-LLM approaches |

#### Ablations (if time permits)

Strip components from TopRoPE one at a time to show each tree primitive contributes:
- Remove tree distance bias
- Remove ancestor relation flag
- Remove chronological order gap
- Remove per-head learned gating λ^(ℓ,h)

### Baseline Details

**Baseline 1: LLaMA 3 (flat text, no topology)**
- Fine-tune LLaMA 3 8B with LoRA (r=64) on RumourEval 2019
- Threads are flattened chronologically as plain text, no tree metadata
- Establishes what the LLM can learn from content alone
- **Result: 0.554 macro-F1** ✅

**Baseline 2: TreeTop + LLaMA 3**
- Same LoRA setup as Baseline 1, but with TreeTop-style serialization
- Each comment encoded as `⟨Comment-ID, User-ID, Content, Parent, depth⟩` (Arora et al. 2024)
- Isolates the effect of having topology metadata in the prompt
- **Result: 0.560 macro-F1** ✅

**Baseline 3: TreeTop + LLaMA 3 (two-stage)**
- Stage 1: Fine-tune LoRA on structural QA tasks (is_leaf, one_hop, same_level, etc.) from GriefSupport data (31.5K examples, 14-class head)
- Stage 2: Load Stage 1 checkpoint, fine-tune on RumourEval with TreeTop serialization
- Tests whether structural pre-training improves downstream stance classification
- **Result: pending** 🔄

**Baseline 4: LLaMA 3 + TopRoPE (two-stage, our contribution)**
- Same two-stage pipeline as Baseline 3, but with TopRoPE attention bias
- TopRoPE injects tree distance, ancestor relation, and chronological order directly into attention logits
- Stage 1: LoRA + TopRoPE learn topology from structural tasks
- Stage 2: Both carry over; the attention-level bias provides structural signal that serialization alone cannot
- **Result: pending** 🔄

**Baseline 5: Graph models**
- Cite existing published numbers where possible (Bi-GCN, RvNN, HDSE)
- Reimplement only if results on the same task/dataset are not available in literature

### Evaluation

- **Task:** RumourEval 2019 Task A — stance classification (support/deny/query/comment)
- **Metrics:** Macro-F1 (primary), per-class F1, accuracy
- **Dataset:** 5,217 train / 1,485 dev / 1,827 test examples from 446 threads
- **Class distribution:** support=925, deny=378, query=395, comment=3,519 (highly imbalanced)

---

## 2. Two-Stage Training Pipeline

### Stage 1: Structural Task Pre-Training

**Purpose:** Teach the model tree topology before seeing the downstream task.

**Data source:** r/GriefSupport (87K submissions, 476K comments), sampled 10K threads with ≥3 comments.

**Tasks (7 of TreeTop's 12):**

| Task | Type | Question format |
|---|---|---|
| are_one_hop_neighbors | Pairwise | Are comments A and B directly connected? |
| are_two_hop_neighbors | Pairwise | Are comments A and B exactly two hops apart? |
| within_subtree | Pairwise | Is comment B in the subtree rooted at A? |
| same_level | Pairwise | Are comments A and B at the same depth? |
| num_children | Node | Does comment A have more than K direct replies? |
| is_leaf | Node | Is comment A a leaf node (no replies)? |
| node_level | Node | Is comment A at depth greater than K? |

**Framing:** 14-class classification (7 tasks × Yes/No). Each task gets its own output neurons so the model can learn task-specific decision boundaries through a single head.

**Data:** 35,000 examples (5,000 per task, balanced), split 90/10 → 31,500 train / 3,500 dev.

### Stage 2: RumourEval Fine-Tuning

**Transfer:** LoRA adapters + TopRoPE bias tables (Baseline 4 only) carry over from Stage 1. Classification head is re-initialized (14-class → 4-class).

**Data:** RumourEval 2019 Task A with TreeTop-style serialization.

---

## 3. Implementation Details

### Model Architecture

- **Base model:** `meta-llama/Meta-Llama-3-8B` (7.5B parameters)
- **Adaptation:** LoRA r=64, α=128, targeting q/k/v/o_proj (~54M trainable params, 0.72%)
- **Classification:** `LlamaForSequenceClassification` — last non-pad token pooling through linear head
- **Attention:** `attn_implementation="eager"` (required for TopRoPE 4D additive mask)
- **Tokenizer:** LLaMA 3 tokenizer + 13 special tokens (including dedicated `<PAD>`)

### TopRoPE Bias (Baseline 4 only)

Adds learned structural bias to attention logits before softmax:

```
s_tj = (q̃_t · k̃_j) / √d_h + λ · b_thread(c(t), c(j)) + M_tj
```

Where `b_thread` combines:
- **Tree distance bias:** `β_T[bucket(dist_T(a,b))]` — 6 buckets
- **Direction bias:** `β_dir[r(a,b)]` — 4 types (same/ancestor/descendant/unrelated)
- **Order bias:** `β_Δ[bucket(|ord(a)-ord(b)|)]` — 8 buckets
- **Gates:** `λ_tree`, `λ_order` — learned scalars controlling bias strength

Total TopRoPE parameters: 20 scalars (6 + 4 + 8 + 2 gates).

### Training Configuration

**Stage 1:**
- LR: 2e-5 (LoRA), 5e-4 (TopRoPE bias)
- Warmup: 20%, max grad norm: 0.5
- Batch: 8, grad accumulation: 2
- Max length: 1024 tokens
- Epochs: 10, patience: 3

**Stage 2 / Single-stage baselines:**
- LR: 1e-4 (LoRA)
- Warmup: 10%, max grad norm: 1.0
- Batch: 4, grad accumulation: 4
- Max length: 2048 tokens
- Epochs: 15, patience: 5
- Loss: weighted cross-entropy (support=1.41, deny=3.45, query=3.30, comment=0.37)

### Infrastructure

- **HPC:** Yale Bouchet cluster, H200 GPUs (141GB VRAM)
- **Environment:** conda `toprope_hs` (PyTorch 2.11, Transformers 5.4, PEFT 0.18)
- **Model cache:** `/home/hs855/project_pi_lm975/hs855/.cache/huggingface/`

---

## 4. Lessons Learned

### What didn't work

| Approach | Problem | Solution |
|---|---|---|
| Generative fine-tuning | Model generates `!!!!` garbage — 1 answer token = too sparse loss | Use classification head |
| `pad_token = eos_token` | Confused last-token pooling, wild accuracy swings | Dedicated `<PAD>` token |
| LoRA r=16 | Only 13.6M trainable params, underfits | Increase to r=64 (54M params) |
| 2-class head for multi-task | Yes/No means different things per task, collapses to one class | 14-class head (task × answer) |
| lr=1e-4 for Stage 1 | Training collapse after epoch 2-3 (loss spike) | Lower to 2e-5 with 20% warmup |

### What worked

- **Classification head** with dedicated `<PAD>` token — stable, no garbage outputs
- **LoRA r=64** — enough capacity to adapt 8B model on small data
- **TreeTop serialization** — consistent improvement over flat text
- **14-class framing** for multi-task — each task gets own output neurons, enables multi-task learning
- **H200 GPUs** — no OOM issues, fast enough for iterative experiments

---

## 5. Where nanochat-master Helps and Doesn't

### Useful as reference

| What | Where in nanochat | Why useful |
|---|---|---|
| RoPE implementation | `nanochat/gpt.py` (rotation matrices, `apply_rotary_pos_emb`) | Understand the exact mechanics we're extending |
| Attention forward pass | `nanochat/gpt.py` (`Attention` class) | See how Q/K rotation + attention scores work end-to-end |
| Causal masking | `nanochat/gpt.py` | Reference for how masking is applied before softmax |

### Not applicable to our project

| nanochat does | We need instead | Why |
|---|---|---|
| Trains from scratch (random init) | Fine-tune pretrained LLaMA 3 | We leverage existing language knowledge |
| Full parameter training | LoRA (r=64) | Can't afford full fine-tune of 8B params |
| Flat sequential text input | Tree-structured thread input with structural bias matrices | Our data has topology |
| Custom tokenizer (BPE from scratch) | LLaMA 3 tokenizer (already trained) | We use the pretrained model's tokenizer |
