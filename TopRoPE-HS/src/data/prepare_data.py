"""
One-time script to build train/dev/test examples from JC's enriched threads.
Reads all_threads_enriched.jsonl, produces per-example JSONL files.

Usage:
    python src/data/prepare_data.py
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
JC_THREADS = PROJECT_ROOT.parent / "TopRoPE-JC" / "data" / "processed" / "rumoureval2019" / "threads" / "all_threads_enriched.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

# Special tokens
TOK_THREAD = "<THREAD>"
TOK_TWITTER = "<TWITTER>"
TOK_REDDIT = "<REDDIT>"
TOK_ROOT = "<ROOT>"
TOK_POST = "<POST>"
TOK_EOC = "<EOC>"
TOK_TARGET_START = "<TARGET_START>"
TOK_TARGET_END = "<TARGET_END>"
TOK_ASK_STANCE = "<ASK_STANCE>"

SPECIAL_TOKENS = [
    TOK_THREAD, TOK_TWITTER, TOK_REDDIT, TOK_ROOT, TOK_POST,
    TOK_EOC, TOK_TARGET_START, TOK_TARGET_END, TOK_ASK_STANCE, "<URL>",
]

# Label mapping (matching JC)
LABEL2ID = {"support": 0, "deny": 1, "query": 2, "comment": 3}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# Text normalization regexes
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
USER_RE = re.compile(r"@\w+")
WS_RE = re.compile(r"\s+")


def normalize_post_text(text):
    """Lightly normalize post text (matching JC's implementation)."""
    if text is None:
        text = ""
    text = str(text)
    text = URL_RE.sub("<URL>", text)
    text = USER_RE.sub("<USER>", text)
    text = WS_RE.sub(" ", text).strip()
    if text == "":
        return "<EMPTY_POST>"
    return text


def get_ancestor_chain_ids(posts_by_id, target_post_id):
    """Get ordered list of ancestor post IDs from root to target (excluding target)."""
    chain = []
    curr = posts_by_id[target_post_id].get("parent_id")
    while curr is not None and curr in posts_by_id:
        chain.append(curr)
        curr = posts_by_id[curr].get("parent_id")
    chain.reverse()  # root first
    return chain


def serialize_posts(thread_obj, selected_posts, target_post_id):
    """Serialize selected posts into a single string with special tokens."""
    platform_token = TOK_TWITTER if thread_obj["platform"] == "twitter" else TOK_REDDIT
    pieces = [TOK_THREAD, platform_token]

    for post in selected_posts:
        role_token = TOK_ROOT if post["is_source"] else TOK_POST
        text = normalize_post_text(post["text"])
        if post["post_id"] == target_post_id:
            text = f"{TOK_TARGET_START} {text} {TOK_TARGET_END}"
        pieces.extend([role_token, text, TOK_EOC])

    pieces.append(TOK_ASK_STANCE)
    return " ".join(pieces)


def build_examples_for_thread(thread_obj):
    """Build Task-A examples from one enriched thread."""
    posts = thread_obj["posts"]
    # Sort by chrono_rank
    sorted_posts = sorted(posts, key=lambda p: p["chrono_rank"])

    # Build lookup by post_id
    posts_by_id = {p["post_id"]: p for p in sorted_posts}

    examples = []
    for idx, target_post in enumerate(sorted_posts):
        target_id = target_post["post_id"]

        # Visible posts: all posts with chrono_rank <= target's chrono_rank
        visible_posts = sorted_posts[:idx + 1]

        # Get post IDs in order
        visible_post_ids = [p["post_id"] for p in visible_posts]

        # Serialize
        serialized_text = serialize_posts(thread_obj, visible_posts, target_id)

        # Build parent/depth/chrono lookups for tree features
        parent_lookup = {}
        depth_lookup = {}
        chrono_rank_lookup = {}
        for p in visible_posts:
            pid = p["post_id"]
            parent_lookup[pid] = p.get("parent_id")
            depth_lookup[pid] = p.get("depth", 0)
            chrono_rank_lookup[pid] = p.get("chrono_rank", 0)

        # Label (None for test)
        label = target_post.get("label")

        example = {
            "example_id": f"{thread_obj['thread_id']}__{target_id}",
            "thread_id": thread_obj["thread_id"],
            "split": thread_obj["split"],
            "platform": thread_obj["platform"],
            "target_post_id": target_id,
            "target_is_source": target_post["is_source"],
            "target_depth": target_post.get("depth", 0),
            "target_chrono_rank": target_post.get("chrono_rank", 0),
            "label": label,
            "label_id": LABEL2ID.get(label) if label else None,
            "num_visible_posts": len(visible_posts),
            "visible_post_ids": visible_post_ids,
            "serialized_text": serialized_text,
            # Store tree structure info for TopRoPE
            "parent_lookup": parent_lookup,
            "depth_lookup": depth_lookup,
            "chrono_rank_lookup": chrono_rank_lookup,
        }
        examples.append(example)

    return examples


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Read enriched threads
    print(f"Reading threads from {JC_THREADS}")
    threads = []
    with open(JC_THREADS) as f:
        for line in f:
            threads.append(json.loads(line))
    print(f"Loaded {len(threads)} threads")

    # Build examples per split
    split_examples = {"train": [], "dev": [], "test": []}
    for thread_obj in threads:
        examples = build_examples_for_thread(thread_obj)
        split = thread_obj["split"]
        split_examples[split].extend(examples)

    # Write JSONL files
    for split, examples in split_examples.items():
        out_path = OUTPUT_DIR / f"{split}.jsonl"
        with open(out_path, "w") as f:
            for ex in examples:
                f.write(json.dumps(ex) + "\n")
        print(f"{split}: {len(examples)} examples -> {out_path}")

    # Compute and write manifest
    train_labels = [ex["label"] for ex in split_examples["train"] if ex["label"] is not None]
    label_counts = Counter(train_labels)
    total = sum(label_counts.values())
    num_classes = len(LABEL2ID)
    class_weights = {}
    for label, count in label_counts.items():
        class_weights[label] = total / (num_classes * count)

    manifest = {
        "label2id": LABEL2ID,
        "id2label": ID2LABEL,
        "class_weights": class_weights,
        "class_weights_list": [class_weights.get(ID2LABEL[i], 1.0) for i in range(num_classes)],
        "split_counts": {split: len(exs) for split, exs in split_examples.items()},
        "train_label_distribution": dict(label_counts),
        "special_tokens": SPECIAL_TOKENS,
    }
    manifest_path = OUTPUT_DIR / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest written to {manifest_path}")
    print(f"Label distribution: {dict(label_counts)}")
    print(f"Class weights: {class_weights}")


if __name__ == "__main__":
    main()
