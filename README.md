# TopRoPE: Topology-Aware Position Encoding for Threaded Discussions

### CPSC 5770: Large Language Models, Yale University

Topology-aware rotary attention for Reddit controversy classification.

This repository contains the code, data processing notebooks, training notebooks, SLURM wrappers, and saved results for the CPSC 5770 class final project on whether decoder-only language models can benefit from attention-level discussion-tree structure. The core experiment injects learned biases for chronological order, tree distance, ancestor direction, and key-comment length normalization into self-attention, then evaluates the method on the Reddit controversy dataset from Hessel and Lee (2019).

## Project Question

Online discussions are not just flat text sequences. A thread's meaning depends on both chronology and reply topology: who replied to whom, how far comments are in the reply tree, and when comments arrived. This project asks:

Can a pretrained decoder-only language model be made aware of discussion topology in a way that improves thread-level controversy classification, without replacing the language-modeling backbone?

## Repository Layout

```text
TopRoPE/
  notebooks/   Data prep, training, analysis, and executed notebook artifacts
  jobs/        SLURM wrappers used to execute the main notebooks
  data/
    raw/       Original dataset archives and extracted raw files
    processed/controversy_hessel_lee/
               Processed Reddit controversy data, splits, manifests, and results
  analysis/    Earlier diagnostic and comparison notebooks/outputs
  logs/        SLURM log outputs
  baselines/   External baseline code retained for reference
```

The project is notebook-first. The main reproducible entry points are the
notebooks listed in the artifact table below, and the corresponding `jobs/*.sbatch`
files show exactly how the reported runs were executed on the cluster.

## Data

The main dataset is the Reddit controversy-causing posts prediction dataset from:

[Something’s Brewing! Early Prediction of Controversy-causing Posts from Discussion Features](https://aclanthology.org/N19-1166/) (Hessel & Lee, NAACL 2019)

Raw and processed artifacts:

- Raw release archive: `data/raw/controversy_hessel_lee/controversy_data_release.zip`
- Dataset manifest: `data/processed/controversy_hessel_lee/controversy_dataset_manifest.json`
- Fold summary: `data/processed/controversy_hessel_lee/fold_split_summary.json`
- Main fold-00 table: `data/processed/controversy_hessel_lee/fold00_inf_model_table.csv`
- Small-model serialized data: `data/processed/controversy_hessel_lee/m0_len2560_fold00_inf_earlyfirst/`
- Llama-3.1-tokenized serialized data: `data/processed/controversy_hessel_lee/llama31tok_m0_len2560_fold00_inf_earlyfirst/`

The raw dataset files are not intended to be uploaded to GitHub. They should be
obtained from the original Hessel and Lee release or provided separately if the
course staff requests a full local reproduction archive. The GitHub repository
should keep the code, notebooks, SLURM jobs, manifests, and lightweight result
JSON/JSONL files.

All reported experiments use fold 00, the full-observation window `inf`, and
maximum sequence length 2560. Threads are serialized from the root post plus
chronologically ordered comments. Later comments are dropped when the sequence
would exceed 2560 tokens; rare remaining overflows are handled by clipping root
text. Fold 00 contains 9,030 train, 3,000 validation, and 3,000 test examples,
with balanced controversial/non-controversial labels in each split.

## Variant Names and Artifact Map

The final report uses readable names. The repository stores older internal run IDs. Use this table to map report names to notebooks and result files.

| Report name | Internal run directory | Notebook | SLURM job | Main result files |
|---|---|---|---|---|
| From-scratch Baseline, M0 | `m0_full_5seed_len2560_fold00_inf_earlyfirst` | `notebooks/TopRoPE-v3-Controversy-M0-full-run.ipynb` | `jobs/run-TopRoPE-v3-Controversy-M0-full.sbatch` | `data/processed/controversy_hessel_lee/models/m0_full_5seed_len2560_fold00_inf_earlyfirst/m0_full_summary.json`, `m0_full_results.json` |
| Fine-tuned Baseline, P0 | `p0_llama31_pilot_len2560_fold00_inf_earlyfirst` | `notebooks/TopRoPE-v4-P0-llama31-Controversy-pilot-run.ipynb` | `jobs/run-TopRoPE-v4-P0-llama31-Controversy-pilot.sbatch` | `data/processed/controversy_hessel_lee/models/p0_llama31_pilot_len2560_fold00_inf_earlyfirst/p0_pilot_summary.json`, `p0_pilot_results.json` |
| From-scratch TopRoPE with Shared Gates | `m7_single_gate_refined_rerun_pilot_len2560_fold00_inf_earlyfirst` | `notebooks/TopRoPE-v3-Controversy-M7-rerun-pilot-run.ipynb` | `jobs/run-TopRoPE-v3-Controversy-M7-rerun-pilot.sbatch` | `data/processed/controversy_hessel_lee/models/m7_single_gate_refined_rerun_pilot_len2560_fold00_inf_earlyfirst/m7_rerun_pilot_summary.json`, `m7_rerun_pilot_results.json` |
| Fine-tuned TopRoPE with Shared Gates | `p7_llama31_pilot_len2560_fold00_inf_earlyfirst` | `notebooks/TopRoPE-v4-P7-llama31-Controversy-pilot-run.ipynb` | `jobs/run-TopRoPE-v4-P7-llama31-Controversy-pilot.sbatch` | `data/processed/controversy_hessel_lee/models/p7_llama31_pilot_len2560_fold00_inf_earlyfirst/p7_pilot_summary.json`, `p7_pilot_results.json` |
| From-scratch TopRoPE with Separate Gates, M4 | `m4_separate_gates_refined_pilot_len2560_fold00_inf_earlyfirst` | `notebooks/TopRoPE-v3-Controversy-M4-pilot-run.ipynb` | `jobs/run-TopRoPE-v3-Controversy-M4-pilot.sbatch` | `data/processed/controversy_hessel_lee/models/m4_separate_gates_refined_pilot_len2560_fold00_inf_earlyfirst/m4_pilot_summary.json`, `m4_pilot_results.json` |
| Fine-tuned TopRoPE with Separate Gates, P4 | `p4_llama31_pilot_len2560_fold00_inf_earlyfirst` | `notebooks/TopRoPE-v4-P4-llama31-Controversy-pilot-run.ipynb` | `jobs/run-TopRoPE-v4-P4-llama31-Controversy-pilot.sbatch` | `data/processed/controversy_hessel_lee/models/p4_llama31_pilot_len2560_fold00_inf_earlyfirst/p4_pilot_summary.json`, `p4_pilot_results.json` |
| From-scratch Order-only Ablation | `m2_order_only_single_gate_refined_rerun_pilot_len2560_fold00_inf_earlyfirst` | `notebooks/TopRoPE-v3-Controversy-M2-rerun-pilot-run.ipynb` | `jobs/run-TopRoPE-v3-Controversy-M2-rerun-pilot.sbatch` | `data/processed/controversy_hessel_lee/models/m2_order_only_single_gate_refined_rerun_pilot_len2560_fold00_inf_earlyfirst/m2_rerun_pilot_summary.json`, `m2_rerun_pilot_results.json` |
| From-scratch Tree-only Ablation | `m3_tree_only_single_gate_refined_rerun_pilot_len2560_fold00_inf_earlyfirst` | `notebooks/TopRoPE-v3-Controversy-M3-rerun-pilot-run.ipynb` | `jobs/run-TopRoPE-v3-Controversy-M3-rerun-pilot.sbatch` | `data/processed/controversy_hessel_lee/models/m3_tree_only_single_gate_refined_rerun_pilot_len2560_fold00_inf_earlyfirst/m3_rerun_pilot_summary.json`, `m3_rerun_pilot_results.json` |

Additional artifacts:

- From-scratch baseline hyperparameter sweep: `notebooks/TopRoPE-v3-Controversy-M0-pilot-sweep.ipynb`, `jobs/run-TopRoPE-v3-Controversy-M0-pilot-sweep.sbatch`, `data/processed/controversy_hessel_lee/models/m0_pilot_sweep_len2560_fold00_inf_earlyfirst/`
- Data preparation: `notebooks/TopRoPE-v3-Data-Prep.ipynb`, `notebooks/TopRoPE-v3-Controversy-M0-prep.ipynb`, `notebooks/TopRoPE-v4-Llama31-Controversy-Prep.ipynb`

## Main Results

Accuracy is the primary metric; macro-F1 is reported at the same selected epoch.
For the final report table, single-seed runs are selected by highest validation
accuracy. Some `*_summary.json` files store the notebook checkpoint selected by
another criterion, so use the epoch-level `*_results.json` logs when auditing the
exact report table.

| Setting | Variant | Seeds | Epoch | Val. Acc. | Macro-F1 |
|---|---|---:|---:|---:|---:|
| v3 small Llama | From-scratch Baseline, Five Seeds | 5 | 2-4 | 0.712 +/- 0.006 | 0.711 +/- 0.007 |
| v3 small Llama | From-scratch Baseline | 1 | 4 | 0.704 | 0.704 |
| v3 small Llama | From-scratch TopRoPE with Shared Gates | 1 | 2 | 0.706 | 0.701 |
| v3 small Llama | From-scratch TopRoPE with Separate Gates | 1 | 2 | 0.673 | 0.670 |
| v3 small Llama | From-scratch Order-only Ablation | 1 | 6 | 0.701 | 0.700 |
| v3 small Llama | From-scratch Tree-only Ablation | 1 | 5 | 0.708 | 0.708 |
| v4 Llama-3.1-8B | Fine-tuned Baseline | 1 | 4 | 0.807 | 0.807 |
| v4 Llama-3.1-8B | Fine-tuned TopRoPE with Separate Gates | 1 | 4 | 0.787 | 0.787 |
| v4 Llama-3.1-8B | Fine-tuned TopRoPE with Shared Gates | 1 | 4 | 0.806 | 0.806 |

The from-scratch five-seed baseline uses seeds 11, 13, 17, 19, and 23. All other
main reported runs use seed 13.

## Methods Summary

The baseline serializes the thread into text and applies ordinary causal
self-attention. TopRoPE adds a learned structural bias to the attention logit
between tokens from different comments:

```text
attention_logit =
  scaled_dot_product_attention
  + causal/padding mask
  + gate * (order_bias + tree_distance_bias + tree_direction_bias - log(key_comment_length))
```

The variants differ as follows:

| Variant | Chronological order bias | Tree-distance and direction bias | Gate structure |
|---|---:|---:|---|
| Baseline | No | No | None |
| TopRoPE with Shared Gates | Yes | Yes | One shared scalar gate |
| TopRoPE with Separate Gates | Yes | Yes | Separate order/tree gates |
| Order-only Ablation | Yes | No | One shared scalar gate |
| Tree-only Ablation | No | Yes | One shared scalar gate |

## Training Configuration

From-scratch v3 model:

- Backbone: 4-layer `LlamaForSequenceClassification`
- Hidden size: 256
- Heads: 4
- Intermediate size: 1024
- Trainable parameters: about 17.06M
- Max sequence length: 2560
- Optimizer: AdamW
- Learning rate: 1e-4
- Effective batch size: 16 (`batch_size=2`, `grad_accum_steps=8`)
- Weight decay: 0.01
- Warmup ratio: 0.06
- Max grad norm: 1.0
- Epochs: up to 8
- Early stopping patience: 2

Fine-tuned v4 model:

- Backbone: `meta-llama/Llama-3.1-8B`
- Loading: 4-bit QLoRA
- LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.05
- LoRA modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`
- Trainable components: LoRA adapters, classification head, new-token embedding deltas, and TopRoPE bias/gate parameters for structural variants
- Max sequence length: 2560
- Effective batch size: 16
- Epochs: 4 for the main reported pilots
- Learning rates: 3e-5 for LoRA parameters and 1e-4 for structural tables, gates, classification head, and new-token deltas

## Reproducing the Main Runs

The original experiments were run as single-GPU SLURM jobs on the Yale YCRC
cluster using the environment at:

```bash
/gpfs/radev/home/jc4647/.conda/envs/llm_env
```

Typical dependencies include PyTorch, Transformers, PEFT, bitsandbytes,
scikit-learn, pandas, numpy, Jupyter, and Weights & Biases. The Llama-3.1 runs
also require access to `meta-llama/Llama-3.1-8B`. A pinned dependency list is
provided in `requirements.txt`; on an HPC cluster, install the CUDA-compatible
PyTorch build required by the system before installing the rest of the file if
needed.

From the repository root, submit jobs with:

```bash
sbatch jobs/run-TopRoPE-v3-Controversy-M0-full.sbatch
sbatch jobs/run-TopRoPE-v3-Controversy-M7-rerun-pilot.sbatch
sbatch jobs/run-TopRoPE-v3-Controversy-M4-pilot.sbatch
sbatch jobs/run-TopRoPE-v3-Controversy-M2-rerun-pilot.sbatch
sbatch jobs/run-TopRoPE-v3-Controversy-M3-rerun-pilot.sbatch

sbatch jobs/run-TopRoPE-v4-P0-llama31-Controversy-pilot.sbatch
sbatch jobs/run-TopRoPE-v4-P4-llama31-Controversy-pilot.sbatch
sbatch jobs/run-TopRoPE-v4-P7-llama31-Controversy-pilot.sbatch
```

Each job executes its notebook with `jupyter nbconvert --execute` and writes an
`.executed.ipynb` file back to `notebooks/`. Result JSON/JSONL files are written
under `data/processed/controversy_hessel_lee/models/<run_id>/`.

To execute a notebook manually, use the same pattern as the SLURM scripts:

```bash
/gpfs/radev/home/jc4647/.conda/envs/llm_env/bin/python -m jupyter nbconvert \
  --to notebook \
  --execute notebooks/TopRoPE-v4-P7-llama31-Controversy-pilot-run.ipynb \
  --ExecutePreprocessor.timeout=-1 \
  --output TopRoPE-v4-P7-llama31-Controversy-pilot-run.executed.ipynb \
  --output-dir notebooks
```

## Compute

Experiments were run locally as single-GPU SLURM jobs on the Yale YCRC cluster.
The v3 from-scratch runs used NVIDIA L40S/H200 GPUs depending on availability.
The v4 Llama-3.1-8B QLoRA runs used NVIDIA L40S, H100 80GB, and H200 GPUs
depending on availability and system assignment.

## Notes for Readers

- `M*` names refer to from-scratch small Llama experiments.
- `P*` names refer to pretrained Llama-3.1-8B QLoRA experiments.
- `fold00`, `inf`, `len2560`, and `earlyfirst` are part of the run IDs because
  they fix the data split, observation window, sequence length, and truncation
  policy.
- The main report is a controlled ablation study, not a direct state-of-the-art
  comparison. Published controversy results often use different early-prediction
  and cross-validation protocols.

## Reproducibility Summary

- Source code: this repository contains the notebooks, SLURM wrappers, processed
  manifests, and saved result JSON/JSONL files needed to audit the experiments.
- Running instructions: use the `jobs/*.sbatch` commands above, or execute the
  same notebooks manually with `jupyter nbconvert --execute`.
- Environment: `requirements.txt` records the main Python dependencies and
  versions captured from the experiment environment.
- Compute: single-GPU Yale YCRC SLURM jobs; v3 used L40S/H200-class GPUs and v4
  used L40S, H100 80GB, or H200 GPUs depending on availability.
- Dataset: Hessel and Lee (2019) Reddit controversy dataset, processed into
  fold 00 with balanced train/validation/test splits.
- Preprocessing: full `inf` observation window, chronological thread
  serialization, max length 2560, later-comment truncation, rare root clipping,
  and Llama-3.1 special-token registration for v4.
- Hyperparameters: listed in the Training Configuration section and frozen from
  the M0 pilot sweep for the from-scratch runs.
- Metrics: validation accuracy is the primary metric; macro-F1 is also reported
  at the selected epoch.
- Results: the main result table above maps each report row to exact notebooks
  and JSON result artifacts.
