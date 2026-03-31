"""
Rebuild structural task data with:
1. Tree metadata (parent_lookup, depth_lookup, chrono_rank_lookup, visible_post_ids)
2. Task prefix [TASK: xxx]
3. 14-class labels (task × Yes/No)

Usage:
    python3 src/data/rebuild_structural_tasks.py
"""

import json
import random
from pathlib import Path
from collections import Counter, defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

TASKS = [
    'are_one_hop_neighbors', 'are_two_hop_neighbors', 'within_subtree',
    'same_level', 'num_children', 'is_leaf', 'node_level',
]

TASK_PREFIX = {
    'are_one_hop_neighbors': 'ONE_HOP',
    'are_two_hop_neighbors': 'TWO_HOP',
    'within_subtree': 'WITHIN_SUBTREE',
    'same_level': 'SAME_LEVEL',
    'num_children': 'NUM_CHILDREN',
    'is_leaf': 'IS_LEAF',
    'node_level': 'NODE_LEVEL',
}

LABEL_14CLS = {}
for i, task in enumerate(TASKS):
    LABEL_14CLS[f'{task}_Yes'] = i * 2
    LABEL_14CLS[f'{task}_No'] = i * 2 + 1


def main():
    # Source: rebuild from the original structural task builder
    # This re-runs the full pipeline to include tree metadata
    import sys
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.data.build_structural_tasks import build_thread_trees, generate_examples

    submissions_path = PROJECT_ROOT / "GriefSupport_submissions.parquet"
    comments_path = PROJECT_ROOT / "GriefSupport_comments.parquet"
    output_dir = PROJECT_ROOT / "data" / "structural_tasks_full"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build threads (same params as original)
    threads = build_thread_trees(
        submissions_path, comments_path,
        min_comments=3, max_threads=10000, seed=42,
    )

    # Generate examples (now includes tree metadata)
    print(f"\nGenerating examples...")
    examples = generate_examples(threads, examples_per_task=5000, seed=42)

    # Add task prefix and 14-class labels
    for ex in examples:
        prefix = TASK_PREFIX[ex['task']]
        ex['serialized_thread'] = f'[TASK: {prefix}] ' + ex['serialized_thread']
        label_key = f"{ex['task']}_{ex['answer']}"
        ex['label_14cls'] = LABEL_14CLS[label_key]
        ex['label_14cls_name'] = label_key

    # Split 90/10
    random.seed(42)
    random.shuffle(examples)
    split_idx = int(len(examples) * 0.9)
    train_examples = examples[:split_idx]
    dev_examples = examples[split_idx:]

    # Write
    for split, exs in [("train", train_examples), ("dev", dev_examples)]:
        path = output_dir / f"{split}.jsonl"
        with open(path, "w") as f:
            for ex in exs:
                f.write(json.dumps(ex) + "\n")
        print(f"{split}: {len(exs)} examples -> {path}")

    # Verify tree metadata present
    with open(output_dir / "train.jsonl") as f:
        sample = json.loads(f.readline())
    print(f"\nSample keys: {list(sample.keys())}")
    print(f"Has parent_lookup: {'parent_lookup' in sample}")
    print(f"Has visible_post_ids: {'visible_post_ids' in sample}")
    print(f"Has label_14cls: {'label_14cls' in sample}")
    print(f"Num visible posts: {len(sample.get('visible_post_ids', []))}")

    # Manifest
    task_counts = defaultdict(int)
    for ex in examples:
        task_counts[ex["task"]] += 1

    manifest = {
        "num_examples": len(examples),
        "train_count": len(train_examples),
        "dev_count": len(dev_examples),
        "task_counts": dict(task_counts),
        "label_14cls_map": LABEL_14CLS,
        "num_labels": 14,
        "has_tree_metadata": True,
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nDone! {len(examples)} examples with tree metadata")


if __name__ == "__main__":
    main()
