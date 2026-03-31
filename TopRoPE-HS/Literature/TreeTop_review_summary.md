# TreeTop ICLR 2025 Review Summary

**Paper:** TreeTop: Topology-Aware Fine-Tuning for LLM Conversation Tree Understanding
**Venue:** ICLR 2025
**Decision:** Reject
**Scores:** 3 (reject), 6 (marginally above), 5 (marginally below), 5 (marginally below)

---

## Area Chair Meta-Review

> "Some tasks appear too simplistic, achieving near-perfect accuracy, which may not serve as meaningful benchmarks; the generalizability of the results is questionable due to the predominant use of data derived from Reddit; the novelty of the paper."

Reviewers were not fully satisfied by the rebuttal.

---

## Reviewer 8zwd — Score: 3 (reject)

### Criticisms
1. **Tasks too easy** — "What's the point if a LLM can already achieve 100% accuracy?"
2. **Reddit-only data** — may limit generalizability to other platforms
3. **Ethics discussion shallow** — briefly touches over-moderation/echo chambers without safeguards
4. **Only Gemini results** — "bluntly telling the authors work for a certain company"
5. **Wrong font**

### Author Rebuttal
1. Zero-shot accuracies are 40-70%; only reach 93-100% after fine-tuning. Held-out tasks only reach 63-86%.
2. Cross-platform transfer shown on PHEME9 (Twitter data): 87.1% accuracy vs PHAROS 75.9%.
3. Added expanded ethics discussion with content moderation safeguards.
4. Pointed to experiments with Gemma-2B, PaLM-Bison, plus ablations with Phi Mini and Mistral 7B.
5. Fixed font.

### Outcome: **Reviewer did not respond or change score.**

---

## Reviewer jnJR — Score: 6 (marginally above)

### Criticisms
1. **Missing baseline** — Why not compare TreeTop against LLM fine-tuned with non-TreeTop encoded conversations?

### Author Rebuttal
1. Added Appendix H with PC vs PCT encoding ablation:
   - Controversy: PC=73.9 F1, TT=85.0 F1
   - Fake News: PC=93.5 F1, TT=91.0 F1
   - Rumor: PC=69.7 F1, TT=80.7 F1

### Reviewer Follow-up
Confused by Table 3 vs Appendix H numbers being the same for Gemini-TT. Authors clarified: Table 3 = Gemini-TT (structural fine-tuning + downstream fine-tuning), Appendix H adds comparison rows for Gemini-PC and Gemini-PCT (downstream fine-tuning only, with different input encodings).

### Outcome: **Score maintained at 6.** Most supportive reviewer.

---

## Reviewer iBfG — Score: 5 (marginally below)

### Criticisms
1. **No longitudinal/multi-tree modeling** — doesn't address how trees evolve over time
2. **No cross-tree user modeling** — same user across multiple conversations not considered
3. **17 tasks not weighted or prioritized** — no insight into task importance or associations
4. **Only traditional GNN baselines** — lacks comparison with recent graph-based reasoning methods
5. **Prompt sensitivity unclear** — how much do prompt variations affect results?

### Author Rebuttal
1. Single-tree focus is intentional; multi-tree is future work.
2. Cross-tree user modeling possible in principle; added as future work.
3. All 12 training tasks weighted equally for simplicity; results show this works across all downstream tasks.
4. Compared against DFE-GCN (controversy), PHAROS and NRA MOS-GAT (rumor). TreeTop tasks are analogous to general graph tasks (edge existence, node classification).
5. Used 2-3 prompt variants per task during fine-tuning for robustness. Models generalize to unseen prompts.

### Outcome: **Score maintained at 5.** Concerns about novelty and scope remained.

---

## Reviewer 5ohp — Score: 5 (marginally below)

### Criticisms
1. **Writing unclear** — "I did not catch how you finetune LLMs with the TreeTop framework"
2. **Baselines and related works outdated**
3. **No connection to dialogue systems** — how does understanding conversation trees help response generation?

### Author Rebuttal
1. Added fine-tuning details to Section 4.1.
2. Argued this is one of the first works on LLMs + conversation trees; compared with most recent applicable works (PHAROS, DFE-GCN).
3. Social media conversation trees are structurally different from two-person dialogues. TreeTop exploits topology patterns (branching = controversy, specific tree shapes = rumors).

### Reviewer Response
> "My concerns regarding the **novelty** of the work, its **scope of applicability**, and the **limited recent relevant studies** remain unresolved."

### Outcome: **Score maintained at 5.** Unconvinced on novelty.

---

## Key Takeaways for Our Project

### What reviewers found weak (opportunities for TopRoPE):

1. **Novelty concerns** — TreeTop only serializes topology into the prompt (input-level). Our TopRoPE injects it into attention geometry — a fundamentally different and more principled approach. This addresses the novelty criticism directly.

2. **"Gemini-PC and Gemini-PCT results are almost same"** — TreeTop's own ablation shows that just putting topology in the prompt doesn't help much without structural fine-tuning. Our approach (attention-level bias) should help even without pre-training.

3. **No architectural modification** — TreeTop treats the LLM as a black box, only changing the input format. TopRoPE modifies the attention mechanism itself — this is a deeper, more interesting contribution.

4. **Generalizability beyond Reddit** — We should evaluate on multiple platforms/datasets (PHEME9 Twitter data already in pipeline).

5. **Missing fine-tuning baselines** — Reviewer jnJR asked for comparison against non-TreeTop fine-tuning. We already have this (Exp 1 = flat text, Exp 2 = TreeTop, Exp 3/4 = with pre-training).

### What reviewers found strong (we should keep):
- Comprehensive structural task design
- Cross-platform transfer (Reddit pre-training → Twitter evaluation)
- Early detection capability
- Multiple model architecture experiments
