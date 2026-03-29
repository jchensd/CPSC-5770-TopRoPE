# Plan: Fine-tune LLaMA 3 8B + LoRA — Baselines 3 & 2 on RumourEval 2019

## Context

CPSC-5770 TopRoPE project. Division of labor (decided 2026-03-28):
- **HS (Huifeng):** Baseline 3 (flat text) and Baseline 2 (TreeTop serialization) — both using LLaMA 3 8B + LoRA
- **JC (Jingyi):** Baseline 4 (LLaMA 3 + LoRA + TopRoPE attention bias) — the core contribution

All work goes in `TopRoPE-HS/`. JC's `TopRoPE-JC/` is read-only reference.

### What the baselines prove

| Comparison | Research Question |
|---|---|
| 3 vs 2 | Does input-level topology serialization help vs. no topology? (validates that topology matters) |
| 4 vs 3 (JC) | Does topology at the attention level help at all? |
| 4 vs 2 (JC) | **Core claim** — does attention-level encoding beat input-level encoding? |

HS's Baselines 2 & 3 are the **controls** that JC's Baseline 4 must beat.

---

## Phase 1: Environment Setup (DONE — scripts written)

- `slurm/setup_env.sh` — conda env with torch, transformers, peft, accelerate, etc.
- `slurm/train.sbatch` — SLURM batch job script
- **TODO:** Run `setup_env.sh` on a compute node, `huggingface-cli login` for LLaMA 3 access

---

## Phase 2: Data Pipeline (DONE — verified)

Data prepared from JC's `all_threads_enriched.jsonl`:
- `data/processed/train.jsonl` — 5217 examples
- `data/processed/dev.jsonl` — 1485 examples
- `data/processed/test.jsonl` — 1827 examples
- `data/processed/manifest.json` — label mapping, class weights

Current serialization format (used by Baseline 3):
```
<THREAD> <REDDIT> <ROOT> source_text <EOC> <POST> reply1 <EOC> ... <POST> <TARGET_START> target <TARGET_END> <EOC> <ASK_STANCE>
```

**Baseline 2 needs a different serialization** — TreeTop-style with topology metadata prepended to each comment:
```
<THREAD> <REDDIT> <ROOT> [depth=0] source_text <EOC> <POST> [depth=2, parent=c0, siblings=3] <TARGET_START> target <TARGET_END> <EOC> <ASK_STANCE>
```

---

## Phase 3: Baseline 3 — LLaMA 3 + LoRA, flat text (DONE — code written)

**Purpose:** Lower bound. What can LLaMA learn from content alone, with no tree structure?

**Model:** `LlamaForSequenceClassification` + LoRA (r=16, alpha=32, targets: q/k/v/o_proj)
**Training:** AdamW lr=2e-5, batch=4 (accum=4), 10 epochs, weighted CE loss, early stopping on dev macro-F1
**Config:** `configs/baseline3.yaml`

**Status:** Code complete, ready to run after env setup.

---

## Phase 4: Baseline 2 — TreeTop + LLaMA 3 + LoRA (topology in prompt)

**Purpose:** Control for input-level topology encoding. Same as TreeTop (Arora et al. 2024) but on LLaMA 3 instead of Gemini.

**Key difference from Baseline 3:** Each comment gets topology metadata prepended:
- `[depth=D, parent_gap=G]` before each comment's text
- Same LoRA config, same training — only the data serialization changes

**Files to create/modify:**
- `src/data/prepare_data_baseline2.py` — generate TreeTop-style serialized examples
- `configs/baseline2.yaml`

**Serialization format (TreeTop-style, from Arora et al. 2024 Section 3.1):**

TreeTop encodes each comment as a tuple: `⟨Comment-ID, User-ID, Content, Parent, Node Features⟩`
Comments are sorted by timestamp (chronological order).

Our adaptation for RumourEval (where User-ID is not always available):
```
<THREAD> <REDDIT> ⟨c0, root, source_text, none, depth=0⟩ <EOC> ⟨c1, user, reply_text, c0, depth=1⟩ <EOC> ... ⟨cN, user, <TARGET_START> target <TARGET_END>, cK, depth=D⟩ <EOC> <ASK_STANCE>
```

Each comment gets structural metadata: Comment-ID, Parent-ID, depth. This is the key difference from Baseline 3 (which has no structural metadata).

**Training:** Identical to Baseline 3 (same LoRA, same optimizer, same loss). Only the input text differs.

---

## Verification

1. **Data pipeline:** ✅ Counts match JC (5217/1485/1827)
2. **Baseline 3:** Should get >0.50 dev macro-F1 (LLaMA's pretrained knowledge should beat JC's 17M from-scratch M0=0.50)
3. **Baseline 2:** Should get ≥ Baseline 3 (topology metadata should help or at least not hurt)
4. **Baseline 2 vs 3 gap:** If Baseline 2 >> Baseline 3, topology in prompt already helps a lot. If Baseline 2 ≈ Baseline 3, prompt-level topology isn't enough — motivates TopRoPE (Baseline 4).

---

## Implementation Order

1. ~~`slurm/setup_env.sh` + `slurm/train.sbatch`~~ ✅
2. ~~`src/data/tree_utils.py`~~ ✅
3. ~~`src/data/prepare_data.py` (verified: 5217/1485/1827)~~ ✅
4. ~~`src/data/dataset.py`~~ ✅
5. ~~`src/model/model_builder.py` + `src/training/trainer.py` + `src/training/eval.py`~~ ✅
6. ~~`scripts/train.py` + `configs/baseline3.yaml`~~ ✅
7. **TODO: Set up conda env on HPC compute node**
8. **TODO: Run Baseline 3, verify results**
9. **TODO: `src/data/prepare_data_baseline2.py` — TreeTop-style serialization**
10. **TODO: `configs/baseline2.yaml`**
11. **TODO: Run Baseline 2, compare with Baseline 3**
12. Share results with JC for comparison against Baseline 4
