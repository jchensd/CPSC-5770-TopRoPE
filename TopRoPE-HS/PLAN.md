# Plan: LLM Fine-Tuning for TopRoPE — Experiment Tracker

## Context

CPSC-5770 TopRoPE project. HS handles all LLM fine-tuning experiments. JC handles from-scratch track.
Classification-head approach with LoRA r=64 on LLaMA 3 8B, H200 GPUs.

---

## Completed Results

### RumourEval 2019 — Stance Classification (4-class)
| Exp | What | F1 |
|---|---|---|
| JC M0 | 17M from scratch, no topology | 0.504 |
| **Exp 1** | LLaMA + LoRA r=64, flat text | **0.554** |
| **Exp 2** | LLaMA + LoRA r=64, TreeTop serialization | **0.560** |

---

## Currently Running (as of 2026-03-31)

### RumourEval — Stage 1 pre-training (14-class structural tasks)
| Job ID | Name | What | lr |
|---|---|---|---|
| 6860162 | cls_3av2 | Stage 1, default attention | 2e-5 |
| 6860163 | cls_4av3 | Stage 1, TopRoPE (NaN fix applied) | 2e-5 |
| 6919936 | cls_3av3 | Stage 1, default attention | **5e-5** (sweet spot attempt) |
| 6919777 | cls_3b | Stage 2 with **3a v2** checkpoint → RumourEval | 1e-4 |

### PHEME9 — Rumour Detection (2-class, apple-to-apple with TreeTop paper)
| Job ID | Name | What |
|---|---|---|
| 6922819 | ph9_e1 | Flat text, no topology |
| 6922820 | ph9_e2 | TreeTop serialization |

---

## TODO (when jobs finish)

### 1. Check RumourEval Stage 1 results
```bash
for dir in cls_3av2_seed42 cls_3av3_seed42 cls_4av3_seed42; do
  f="outputs/${dir}/training_summary.json"
  python3 -c "import json; d=json.load(open('$f')); print(f'$dir: F1={d[\"best_dev_macro_f1\"]:.4f} ep={d[\"best_epoch\"]}')" 2>/dev/null || echo "$dir: not done"
done
```

### 2. Check PHEME9 results
```bash
for dir in ph9_e1_seed42 ph9_e2_seed42; do
  f="outputs/${dir}/training_summary.json"
  python3 -c "import json; d=json.load(open('$f')); print(f'$dir: F1={d[\"best_dev_macro_f1\"]:.4f} ep={d[\"best_epoch\"]}')" 2>/dev/null || echo "$dir: not done"
done
```

### 3. Submit Stage 2 (exp3b/4b) with best Stage 1 checkpoint
```bash
# Use whichever Stage 1 has highest F1
sbatch --job-name=cls_3b --export=CONFIG=configs/cls_exp3b_stage2_r64.yaml,SEED=42,STAGE1_DIR=outputs/<best_3a>_seed42 slurm/run_experiment_cls.sbatch
sbatch --job-name=cls_4b --export=CONFIG=configs/cls_exp4b_stage2_toprope.yaml,SEED=42,STAGE1_DIR=outputs/<best_4a>_seed42 slurm/run_experiment_cls.sbatch
```

### 4. Submit PHEME9 with Stage 1 pre-training (after Stage 1 works)
Create configs for PHEME9 exp3/exp4 that load Stage 1 checkpoints and fine-tune on PHEME9 rumour detection.

---

## Full Experiment Matrix

### RumourEval 2019 — Stance Classification
| Exp | Topology | Pre-training | TopRoPE | F1 | Status |
|---|---|---|---|---|---|
| 1 | None | No | No | 0.554 | ✅ Done |
| 2 | TreeTop | No | No | 0.560 | ✅ Done |
| 3b | TreeTop | Yes | No | — | 🔄 Waiting on Stage 1 |
| 4b | TreeTop | Yes | **Yes** | — | 🔄 Waiting on Stage 1 |

### PHEME9 — Rumour Detection (compare with TreeTop paper)
| Exp | Topology | Pre-training | TopRoPE | F1 | Status |
|---|---|---|---|---|---|
| ph9_e1 | None | No | No | — | 🔄 Running |
| ph9_e2 | TreeTop | No | No | — | 🔄 Running |
| ph9_e3 | TreeTop | Yes | No | — | TODO |
| ph9_e4 | TreeTop | Yes | **Yes** | — | TODO |

---

## Debugging History

### Issue 1: Generative approach produces garbage
- **Symptom:** Model generates `!!!!...` instead of label words. 465-906 invalid predictions per epoch.
- **Root cause:** Only 1 answer token gets loss per example. Too sparse for 5K examples — model never learns the output format.
- **Fix:** Switched to classification head approach.

### Issue 2: Pad token = EOS token breaks classification
- **Symptom:** Wild accuracy swings between epochs (0.76 → 0.45 → 0.76). F1 plateaus at 0.47.
- **Root cause:** `LlamaForSequenceClassification` pools from last non-pad token. If pad=eos, can't find the boundary — pools from wrong position in some batches.
- **Fix:** Added dedicated `<PAD>` token separate from EOS.

### Issue 3: LoRA r=16 underfits
- **Symptom:** F1 plateaus around 0.47-0.48 on RumourEval, below JC's from-scratch 0.504.
- **Root cause:** r=16 = 13.6M trainable params (0.18%). Not enough adaptation for 5K examples on 8B model.
- **Fix:** Increased to r=64 = 54M params (0.72%). Result: F1=0.554 (flat), 0.560 (TreeTop).

### Issue 4: OOM on RTX 5000 Ada (32GB)
- **Symptom:** `torch.OutOfMemoryError` during backward pass. CausalLM has full 128K vocab output layer.
- **Fix:** Switched to H200 (141GB). No quantization needed.

### Issue 5: 2-class head collapses on multi-task structural tasks
- **Symptom:** Model predicts all-one-class. F1 stuck at 0.333 (= majority class F1 for balanced binary).
- **Root cause:** 7 tasks share one Yes/No head. "Yes" for is_leaf means something different than "Yes" for one_hop. Model can't learn task-specific boundaries through shared head.
- **Fix:** 14-class head (7 tasks × Yes/No). Each task gets own output neurons.

### Issue 6: Stage 1 lr sensitivity
| lr | Result |
|---|---|
| 1e-4 | Learns fast (F1=0.385 ep2) then collapses (loss spike 0.76→1.58 at ep3) |
| 2e-5 | Stable but too slow (F1=0.378, plateaus at ep1) |
| 5e-5 | Best so far: F1=0.392 at ep3, still improving (running) |

### Issue 7: TopRoPE NaN — three fix attempts
**Problem:** TopRoPE adds learned bias to attention logits. Attention mask has `-inf` at causal/padding positions. Backward pass through `-inf + learned_param` produces NaN in bfloat16.

**Attempt 1:** `final_mask = base_mask + toprope_bias` directly
- Result: **NaN.** Gradients of `(-inf + x)` w.r.t. `x` are NaN in bfloat16.

**Attempt 2:** Only add bias where mask is finite using `torch.isfinite` + indexing
```python
finite_mask = torch.isfinite(base_mask)
final_mask = base_mask.clone()
final_mask[finite_mask] += toprope_bias[finite_mask]
```
- Result: **Still NaN.** `clone()` preserves computation graph through `-inf`. Indexed assignment also causes autograd issues in bfloat16.

**Attempt 3 (current):** Avoid `-inf` entirely. Use `-1e9` instead.
```python
final_mask = toprope_bias.unsqueeze(1).to(dtype)  # all finite
final_mask = final_mask.masked_fill(~allowed.unsqueeze(1), -1e9)  # -1e9 not -inf
```
- Result: **No NaN.** Tested forward + backward. `softmax(-1e9) ≈ 0` same as `softmax(-inf)` but gradients stay finite.

### Issue 8: 3b config had `use_toprope: true` by mistake
- **Symptom:** 3b (Stage 2, should be default attention) ran with TopRoPE enabled → NaN.
- **Fix:** Need to set `use_toprope: false` in 3b config. Always verify configs before submitting.

---

## Lessons Learned (summary)

1. **Classification head > generative** for small data with discrete labels
2. **Dedicated `<PAD>` token** — never reuse EOS
3. **LoRA r=64** for 8B model on small data (54M params > JC's entire 17M model)
4. **14-class head** for multi-task structural reasoning (task × answer)
5. **lr=5e-5** sweet spot for Stage 1 (between collapse at 1e-4 and stagnation at 2e-5)
6. **Never use `-inf` with learned params** — use `-1e9` instead for bfloat16 compatibility
7. **TreeTop helps on stance (structural task) but not rumour detection (content task)** — validates that topology methods need structure-dependent tasks
8. **Always verify config flags** before submitting jobs

---

## Data

```
data/
  processed/                    # RumourEval, flat text (Exp 1)
  processed_baseline2/          # RumourEval, TreeTop serialization (Exp 2/3/4)
  structural_tasks_full/        # Stage 1 structural tasks, 14-class, 35K examples
  pheme9_processed/
    flat/                       # PHEME9, flat text (ph9_e1)
    treetop/                    # PHEME9, TreeTop serialization (ph9_e2)
```
