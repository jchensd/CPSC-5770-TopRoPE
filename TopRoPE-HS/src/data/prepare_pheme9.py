"""
Build PHEME9 rumour detection dataset from raw data.

Task: Binary classification — rumour vs non-rumour per thread.
Each thread = source tweet + reply tree.

TreeTop uses leave-one-event-out cross-validation, but also reports
70:15:15 train/val/test split. We'll do both:
- Combined: all events mixed, 70/15/15 split (for direct TreeTop comparison)
- Per-event: for leave-one-out evaluation

Usage:
    python3 src/data/prepare_pheme9.py
"""

import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PHEME9_DIR = PROJECT_ROOT / "data" / "PHEME9" / "all-rnr-annotated-threads"
OUTPUT_DIR = PROJECT_ROOT / "data" / "pheme9_processed"

# Labels
LABEL2ID = {"non-rumour": 0, "rumour": 1}

# Text normalization
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
USER_RE = re.compile(r"@\w+")
WS_RE = re.compile(r"\s+")


def normalize_text(text):
    if text is None:
        return "<EMPTY_POST>"
    text = str(text)
    text = URL_RE.sub("<URL>", text)
    text = USER_RE.sub("<USER>", text)
    text = WS_RE.sub(" ", text).strip()
    if text == "":
        return "<EMPTY_POST>"
    return text


def load_tweet(filepath):
    """Load a tweet JSON file and extract key fields."""
    with open(filepath, encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    return {
        "id": str(data.get("id", "")),
        "text": data.get("text", ""),
        "created_at": data.get("created_at", ""),
        "user": data.get("user", {}).get("screen_name", "unknown"),
    }


def flatten_structure(structure, parent_id=None):
    """Flatten nested structure dict into list of (child_id, parent_id) pairs."""
    pairs = []
    for node_id, children in structure.items():
        pairs.append((str(node_id), parent_id))
        if isinstance(children, dict):
            pairs.extend(flatten_structure(children, parent_id=str(node_id)))
    return pairs


def build_thread(thread_dir, label):
    """Build a thread dict from a PHEME9 thread directory."""
    thread_id = os.path.basename(thread_dir)

    # Load source tweet
    source_path = os.path.join(thread_dir, "source-tweets", f"{thread_id}.json")
    if not os.path.exists(source_path):
        return None
    source = load_tweet(source_path)

    # Load structure
    structure_path = os.path.join(thread_dir, "structure.json")
    if os.path.exists(structure_path):
        with open(structure_path) as f:
            structure = json.load(f)
        parent_child_pairs = flatten_structure(structure)
    else:
        parent_child_pairs = [(thread_id, None)]

    # Load replies
    reactions_dir = os.path.join(thread_dir, "reactions")
    replies = {}
    if os.path.exists(reactions_dir):
        for fname in os.listdir(reactions_dir):
            if fname.endswith(".json"):
                try:
                    reply = load_tweet(os.path.join(reactions_dir, fname))
                    replies[reply["id"]] = reply
                except (json.JSONDecodeError, KeyError):
                    continue

    # Build posts list ordered by structure
    posts = []
    parent_lookup = {}
    depth_lookup = {}

    # BFS from structure to get depth
    id_to_parent = {child: parent for child, parent in parent_child_pairs}

    # Source post
    posts.append({
        "post_id": thread_id,
        "parent_id": None,
        "text": normalize_text(source["text"]),
        "is_source": True,
        "user": source.get("user", "unknown"),
    })
    parent_lookup[thread_id] = None
    depth_lookup[thread_id] = 0

    # Add replies in order
    chrono_rank = 1
    for child_id, par_id in parent_child_pairs:
        if child_id == thread_id:
            continue  # skip root
        if child_id in replies:
            reply = replies[child_id]
            posts.append({
                "post_id": child_id,
                "parent_id": par_id,
                "text": normalize_text(reply["text"]),
                "is_source": False,
                "user": reply.get("user", "unknown"),
            })
            parent_lookup[child_id] = par_id
            # Compute depth
            d = 0
            curr = child_id
            while curr in id_to_parent and id_to_parent[curr] is not None:
                d += 1
                curr = id_to_parent[curr]
            depth_lookup[child_id] = d

    # Assign chrono ranks
    for i, p in enumerate(posts):
        p["chrono_rank"] = i
        p["depth"] = depth_lookup.get(p["post_id"], 0)

    chrono_rank_lookup = {p["post_id"]: p["chrono_rank"] for p in posts}

    return {
        "thread_id": thread_id,
        "label": label,
        "label_id": LABEL2ID[label],
        "num_posts": len(posts),
        "posts": posts,
        "parent_lookup": parent_lookup,
        "depth_lookup": depth_lookup,
        "chrono_rank_lookup": chrono_rank_lookup,
        "visible_post_ids": [p["post_id"] for p in posts],
    }


def serialize_flat(thread):
    """Flat text serialization (Baseline 1 style)."""
    pieces = ["<THREAD> <TWITTER>"]
    for post in thread["posts"]:
        role = "<ROOT>" if post["is_source"] else "<POST>"
        pieces.extend([role, post["text"], "<EOC>"])
    return " ".join(pieces)


def serialize_treetop(thread):
    """TreeTop-style serialization (Baseline 2 style)."""
    pieces = ["<THREAD> <TWITTER>"]
    for post in thread["posts"]:
        pid = f"c{post['chrono_rank']}"
        parent = "none" if post["parent_id"] is None else f"c{thread['chrono_rank_lookup'].get(post['parent_id'], 0)}"
        depth = post["depth"]
        text = post["text"]
        pieces.append(f"<{pid}, user, {text}, {parent}, depth={depth}> <EOC>")
    return " ".join(pieces)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Collect all threads from all events
    all_threads = []
    event_threads = defaultdict(list)

    for event_dir in sorted(PHEME9_DIR.iterdir()):
        if not event_dir.is_dir():
            continue
        event_name = event_dir.name.replace("-all-rnr-threads", "")

        for label_dir_name, label in [("rumours", "rumour"), ("non-rumours", "non-rumour")]:
            label_dir = event_dir / label_dir_name
            if not label_dir.exists():
                continue
            for thread_dir in sorted(label_dir.iterdir()):
                if not thread_dir.is_dir():
                    continue
                thread = build_thread(str(thread_dir), label)
                if thread and thread["num_posts"] >= 1:
                    thread["event"] = event_name
                    thread["serialized_flat"] = serialize_flat(thread)
                    thread["serialized_treetop"] = serialize_treetop(thread)
                    all_threads.append(thread)
                    event_threads[event_name].append(thread)

    print(f"Total threads: {len(all_threads)}")
    for event, threads in sorted(event_threads.items()):
        labels = Counter(t["label"] for t in threads)
        print(f"  {event}: {len(threads)} threads ({dict(labels)})")

    # 70/15/15 split (matching TreeTop)
    random.seed(42)
    random.shuffle(all_threads)
    n = len(all_threads)
    train_end = int(n * 0.70)
    dev_end = int(n * 0.85)

    splits = {
        "train": all_threads[:train_end],
        "dev": all_threads[train_end:dev_end],
        "test": all_threads[dev_end:],
    }

    # Write flat and treetop versions
    for fmt, text_key in [("flat", "serialized_flat"), ("treetop", "serialized_treetop")]:
        fmt_dir = OUTPUT_DIR / fmt
        fmt_dir.mkdir(parents=True, exist_ok=True)

        for split_name, threads in splits.items():
            out_path = fmt_dir / f"{split_name}.jsonl"
            with open(out_path, "w") as f:
                for t in threads:
                    example = {
                        "thread_id": t["thread_id"],
                        "event": t["event"],
                        "label": t["label"],
                        "label_id": t["label_id"],
                        "num_posts": t["num_posts"],
                        "serialized_text": t[text_key],
                        "parent_lookup": t["parent_lookup"],
                        "depth_lookup": t["depth_lookup"],
                        "chrono_rank_lookup": t["chrono_rank_lookup"],
                        "visible_post_ids": t["visible_post_ids"],
                    }
                    f.write(json.dumps(example) + "\n")
            print(f"  {fmt}/{split_name}: {len(threads)} -> {out_path}")

    # Write manifest
    train_labels = Counter(t["label"] for t in splits["train"])
    total = sum(train_labels.values())
    num_classes = 2
    class_weights = {label: total / (num_classes * count) for label, count in train_labels.items()}

    manifest = {
        "task": "rumour_detection",
        "label2id": LABEL2ID,
        "id2label": {v: k for k, v in LABEL2ID.items()},
        "class_weights": class_weights,
        "class_weights_list": [class_weights.get("non-rumour", 1.0), class_weights.get("rumour", 1.0)],
        "split_counts": {s: len(t) for s, t in splits.items()},
        "train_label_distribution": dict(train_labels),
        "events": {e: len(t) for e, t in event_threads.items()},
    }

    for fmt in ["flat", "treetop"]:
        manifest_path = OUTPUT_DIR / fmt / "manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

    print(f"\nManifest: {manifest}")


if __name__ == "__main__":
    main()
