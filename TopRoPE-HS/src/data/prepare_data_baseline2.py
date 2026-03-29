"""
Build TreeTop-style (Arora et al. 2024) serialized examples for Baseline 2.

TreeTop encoding format per comment:
    ⟨Comment-ID, User-ID, Content, Parent-ID, Node Features⟩
Comments sorted chronologically (by chrono_rank).

Since RumourEval doesn't always have User-IDs, we use a generic placeholder.
Node features: depth in the reply tree.

Usage:
    python3 src/data/prepare_data_baseline2.py
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
JC_THREADS = PROJECT_ROOT.parent / "TopRoPE-JC" / "data" / "processed" / "rumoureval2019" / "threads" / "all_threads_enriched.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed_baseline2"

# Special tokens (same as Baseline 3 for consistency)
TOK_THREAD = "<THREAD>"
TOK_TWITTER = "<TWITTER>"
TOK_REDDIT = "<REDDIT>"
TOK_EOC = "<EOC>"
TOK_TARGET_START = "<TARGET_START>"
TOK_TARGET_END = "<TARGET_END>"
TOK_ASK_STANCE = "<ASK_STANCE>"

# Label mapping (matching JC)
LABEL2ID = {"support": 0, "deny": 1, "query": 2, "comment": 3}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# Text normalization regexes
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
USER_RE = re.compile(r"@\w+")
WS_RE = re.compile(r"\s+")


def normalize_post_text(text):
    if text is None:
        text = ""
    text = str(text)
    text = URL_RE.sub("<URL>", text)
    text = USER_RE.sub("<USER>", text)
    text = WS_RE.sub(" ", text).strip()
    if text == "":
        return "<EMPTY_POST>"
    return text


def serialize_treetop_style(thread_obj, visible_posts, target_post_id):
    """
    Serialize posts using TreeTop encoding (Arora et al. 2024, Section 3.1).

    Each comment is encoded as:
        ⟨comment_id, user, content, parent_id, depth=D⟩

    Comments are sorted chronologically (already the case in visible_posts).
    """
    platform_token = TOK_TWITTER if thread_obj["platform"] == "twitter" else TOK_REDDIT
    pieces = [TOK_THREAD, platform_token]

    for post in visible_posts:
        comment_id = f"c{post['chrono_rank']}"
        parent_id = "none"
        if post["parent_id"] is not None:
            # Find parent's chrono_rank to use as its comment_id
            for vp in visible_posts:
                if vp["post_id"] == post["parent_id"]:
                    parent_id = f"c{vp['chrono_rank']}"
                    break

        depth = post.get("depth", 0)
        text = normalize_post_text(post["text"])

        # Wrap target post
        if post["post_id"] == target_post_id:
            text = f"{TOK_TARGET_START} {text} {TOK_TARGET_END}"

        # TreeTop tuple: ⟨Comment-ID, User-ID, Content, Parent, Node Features⟩
        comment_encoding = f"<{comment_id}, user, {text}, {parent_id}, depth={depth}>"
        pieces.append(comment_encoding)
        pieces.append(TOK_EOC)

    pieces.append(TOK_ASK_STANCE)
    return " ".join(pieces)


def build_examples_for_thread(thread_obj):
    """Build TreeTop-style Task-A examples from one enriched thread."""
    posts = thread_obj["posts"]
    sorted_posts = sorted(posts, key=lambda p: p["chrono_rank"])
    posts_by_id = {p["post_id"]: p for p in sorted_posts}

    examples = []
    for idx, target_post in enumerate(sorted_posts):
        target_id = target_post["post_id"]
        visible_posts = sorted_posts[:idx + 1]
        visible_post_ids = [p["post_id"] for p in visible_posts]

        # TreeTop-style serialization
        serialized_text = serialize_treetop_style(thread_obj, visible_posts, target_id)

        # Store tree structure info (same as baseline3, needed for potential TopRoPE comparison)
        parent_lookup = {}
        depth_lookup = {}
        chrono_rank_lookup = {}
        for p in visible_posts:
            pid = p["post_id"]
            parent_lookup[pid] = p.get("parent_id")
            depth_lookup[pid] = p.get("depth", 0)
            chrono_rank_lookup[pid] = p.get("chrono_rank", 0)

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
            "parent_lookup": parent_lookup,
            "depth_lookup": depth_lookup,
            "chrono_rank_lookup": chrono_rank_lookup,
        }
        examples.append(example)

    return examples


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Reading threads from {JC_THREADS}")
    threads = []
    with open(JC_THREADS) as f:
        for line in f:
            threads.append(json.loads(line))
    print(f"Loaded {len(threads)} threads")

    split_examples = {"train": [], "dev": [], "test": []}
    for thread_obj in threads:
        examples = build_examples_for_thread(thread_obj)
        split = thread_obj["split"]
        split_examples[split].extend(examples)

    for split, examples in split_examples.items():
        out_path = OUTPUT_DIR / f"{split}.jsonl"
        with open(out_path, "w") as f:
            for ex in examples:
                f.write(json.dumps(ex) + "\n")
        print(f"{split}: {len(examples)} examples -> {out_path}")

    # Manifest (same structure as baseline3)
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
    }
    manifest_path = OUTPUT_DIR / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest: {manifest_path}")
    print(f"Label distribution: {dict(label_counts)}")

    # Print sample
    sample = split_examples["train"][5]  # pick one with a few visible posts
    print(f"\nSample (first with >1 post):")
    for ex in split_examples["train"]:
        if ex["num_visible_posts"] > 2:
            print(f"  Example ID: {ex['example_id']}")
            print(f"  Num visible: {ex['num_visible_posts']}")
            print(f"  Text (first 400 chars): {ex['serialized_text'][:400]}")
            break


if __name__ == "__main__":
    main()
