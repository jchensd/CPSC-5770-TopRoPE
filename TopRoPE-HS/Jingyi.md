Hi Huifeng,

I hope you had a wonderful spring break. 

Here’s a quick update on my progress: I built the full data pipeline for canonical thread parsing with parent-pointer repair, derived structural metadata (depth, chronological rank, parent gap, etc.), causal Task A examples where each post only sees earlier context, split-specific JSONL files for train/dev/test, reply-only subsets, a fixed GPT-2 tokenizer with our custom special tokens, sequence-length profiling, and inverse-frequency class weights.
Then, I have run an end-to-end M0 baseline, which is a RoPE-only model with no tree-structural information. This uses LlamaForSequenceClassification from HuggingFace, initialized from scratch (no pretrained weights) with 4 layers, 4 attention heads, hidden dim 256, FFN dim 1024, RoPE positional encoding (θ = 10,000), SiLU activation, RMSNorm, and ~17M trainable parameters.

The next step is adding the TopRoPE thread-relational bias on top of RoPE to see whether tree-structure information helps. I would be happy to walk through any of this in more detail during our meeting.

Best,
Jingyi Chen


