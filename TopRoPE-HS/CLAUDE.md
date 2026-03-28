# Environment
~opt/opt/anaconda3/envs/reddit_venv/bin/python


# Files
## Project proposal
- 'Project Proposal Slides.pdf' (long) and 'Project_Proposal_Short.pdf' (short)

## Literature
- 'Literature'

## Learning Materials
'nanochat-master' folder is related to LLM finetune

# Gap to EMNLP Main
1. Theoretical justification — why attention-level bias beats input-level serialization (expressiveness argument, not just empirical)
2. Scale — need 4-6 datasets (rumor: PHEME, Twitter15/16; controversy; fake news; ideally one non-social-media tree-structured task)
3. Strong baselines — need recent graph-LLM hybrid methods beyond just TreeTop and classic GNNs
4. Analysis depth — attention head visualization (do heads learn different tree primitives?), performance by tree depth/width, failure cases, computational cost
5. Novelty framing — "structural bias in attention" echoes Graphormer; need to clearly articulate what's new about RoPE + learned bias + causal masking combination