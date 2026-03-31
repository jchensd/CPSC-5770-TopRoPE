"""
Build structural QA tasks from GriefSupport threads for Stage 1 pre-training.

Generates TreeTop-style structural tasks (Arora et al. 2024):
- Are_one_hop_neighbors: Is comment A a direct reply to comment B?
- Are_two_hop_neighbors: Are A and B two hops apart in the tree?
- Within_subtree: Is comment A in the subtree rooted at comment B?
- Same_level: Are comments A and B at the same depth?
- Num_children: Does comment A have more than K direct replies?
- Node_level: Is comment A at depth > K?
- Is_leaf: Is comment A a leaf node (no replies)?

Each task is binary (Yes/No), with balanced positive/negative examples.
Threads are sampled whole (never split).

Usage:
    python3 src/data/build_structural_tasks.py [--num_threads 10000] [--examples_per_task 5000]
"""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Text normalization
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
USER_RE = re.compile(r"@\w+")
WS_RE = re.compile(r"\s+")


def normalize_text(text):
    if text is None or pd.isna(text):
        return "<EMPTY_POST>"
    text = str(text)
    text = URL_RE.sub("<URL>", text)
    text = USER_RE.sub("<USER>", text)
    text = WS_RE.sub(" ", text).strip()
    if text in ("", "[removed]", "[deleted]"):
        return "<EMPTY_POST>"
    return text


def build_thread_trees(submissions_path, comments_path, min_comments=3, max_threads=None, seed=42):
    """
    Load GriefSupport data and build thread trees.
    Samples whole threads with >= min_comments comments.

    Returns list of thread dicts with:
        thread_id, posts (list of {post_id, parent_id, text, depth, chrono_rank, is_source, children})
    """
    random.seed(seed)

    print(f"Loading submissions from {submissions_path}")
    subs = pd.read_parquet(submissions_path)
    print(f"Loading comments from {comments_path}")
    comms = pd.read_parquet(comments_path)

    # Count comments per thread and filter
    thread_sizes = comms.groupby("link_id").size()
    valid_threads = thread_sizes[thread_sizes >= min_comments].index.tolist()
    print(f"Threads with >= {min_comments} comments: {len(valid_threads)}")

    # Sample if needed
    if max_threads and max_threads < len(valid_threads):
        valid_threads = random.sample(valid_threads, max_threads)
        print(f"Sampled {max_threads} threads")

    # Index submissions by link_id format
    subs_by_id = {}
    for _, row in subs.iterrows():
        link_id = f"t3_{row['id']}"
        subs_by_id[link_id] = row

    threads = []
    for link_id in valid_threads:
        thread_comments = comms[comms["link_id"] == link_id].sort_values("created_utc")

        # Get submission (root post)
        if link_id not in subs_by_id:
            continue
        sub = subs_by_id[link_id]

        # Build posts list starting with root
        posts = []
        post_lookup = {}

        # Root post
        root_id = link_id  # t3_xxx
        root_post = {
            "post_id": root_id,
            "parent_id": None,
            "text": normalize_text(sub.get("selftext", "") or sub.get("title", "")),
            "is_source": True,
            "created_utc": sub["created_utc"],
            "children": [],
        }
        posts.append(root_post)
        post_lookup[root_id] = root_post

        # Add comments
        for _, row in thread_comments.iterrows():
            comment_id = f"t1_{row['id']}"
            parent_id = row["parent_id"]

            # Ensure parent exists (skip orphans)
            if parent_id not in post_lookup:
                # Parent might be the submission
                if parent_id != link_id:
                    continue

            post = {
                "post_id": comment_id,
                "parent_id": parent_id,
                "text": normalize_text(row.get("body")),
                "is_source": False,
                "created_utc": row["created_utc"],
                "children": [],
            }
            posts.append(post)
            post_lookup[comment_id] = post

            # Register as child of parent
            if parent_id in post_lookup:
                post_lookup[parent_id]["children"].append(comment_id)

        # Compute depth and chrono_rank
        # BFS for depth
        depth_lookup = {root_id: 0}
        queue = [root_id]
        while queue:
            curr = queue.pop(0)
            for child_id in post_lookup[curr]["children"]:
                if child_id in post_lookup:
                    depth_lookup[child_id] = depth_lookup[curr] + 1
                    queue.append(child_id)

        # Chrono rank by created_utc
        sorted_posts = sorted(posts, key=lambda p: p["created_utc"])
        for rank, p in enumerate(sorted_posts):
            p["chrono_rank"] = rank
            p["depth"] = depth_lookup.get(p["post_id"], 0)

        if len(posts) >= min_comments + 1:  # +1 for root
            threads.append({
                "thread_id": link_id,
                "posts": sorted_posts,
                "post_lookup": post_lookup,
                "depth_lookup": depth_lookup,
            })

    print(f"Built {len(threads)} thread trees")
    return threads


def get_ancestors(post_id, post_lookup):
    """Get set of all ancestor IDs (including self)."""
    ancestors = set()
    curr = post_id
    while curr is not None:
        if curr in ancestors:
            break
        ancestors.add(curr)
        curr = post_lookup.get(curr, {}).get("parent_id")
    return ancestors


def is_in_subtree(ancestor_id, descendant_id, post_lookup):
    """Check if descendant_id is in the subtree rooted at ancestor_id."""
    ancestors = get_ancestors(descendant_id, post_lookup)
    return ancestor_id in ancestors


def tree_distance(id_a, id_b, post_lookup, depth_lookup):
    """Compute tree distance between two posts."""
    if id_a == id_b:
        return 0
    # Find LCA
    ancestors_a = get_ancestors(id_a, post_lookup)
    curr = id_b
    lca = None
    while curr is not None:
        if curr in ancestors_a:
            lca = curr
            break
        curr = post_lookup.get(curr, {}).get("parent_id")
    if lca is None:
        return -1
    return depth_lookup.get(id_a, 0) + depth_lookup.get(id_b, 0) - 2 * depth_lookup.get(lca, 0)


# ---- Task generators ----
# Each returns (question_text, answer, comment_ids_involved)

def gen_are_one_hop(thread, positive=True):
    """Are A and B one-hop neighbors (direct parent-child)?"""
    posts = thread["posts"]
    post_lookup = thread["post_lookup"]

    if positive:
        # Find a parent-child pair
        pairs = [(p["parent_id"], p["post_id"]) for p in posts if p["parent_id"] and p["parent_id"] in post_lookup]
        if not pairs:
            return None
        parent_id, child_id = random.choice(pairs)
        return {
            "task": "are_one_hop_neighbors",
            "question": f"Are comments {parent_id} and {child_id} one-hop neighbors (directly connected)?",
            "answer": "Yes",
            "comment_a": parent_id,
            "comment_b": child_id,
        }
    else:
        # Find a pair that are NOT one-hop
        all_ids = [p["post_id"] for p in posts]
        if len(all_ids) < 3:
            return None
        for _ in range(20):
            a, b = random.sample(all_ids, 2)
            dist = tree_distance(a, b, post_lookup, thread["depth_lookup"])
            if dist > 1:
                return {
                    "task": "are_one_hop_neighbors",
                    "question": f"Are comments {a} and {b} one-hop neighbors (directly connected)?",
                    "answer": "No",
                    "comment_a": a,
                    "comment_b": b,
                }
        return None


def gen_are_two_hop(thread, positive=True):
    """Are A and B exactly two hops apart?"""
    posts = thread["posts"]
    post_lookup = thread["post_lookup"]
    depth_lookup = thread["depth_lookup"]
    all_ids = [p["post_id"] for p in posts]

    if len(all_ids) < 3:
        return None

    for _ in range(30):
        a, b = random.sample(all_ids, 2)
        dist = tree_distance(a, b, post_lookup, depth_lookup)
        if positive and dist == 2:
            return {
                "task": "are_two_hop_neighbors",
                "question": f"Are comments {a} and {b} exactly two hops apart in the tree?",
                "answer": "Yes",
                "comment_a": a,
                "comment_b": b,
            }
        elif not positive and dist > 2:
            return {
                "task": "are_two_hop_neighbors",
                "question": f"Are comments {a} and {b} exactly two hops apart in the tree?",
                "answer": "No",
                "comment_a": a,
                "comment_b": b,
            }
    return None


def gen_within_subtree(thread, positive=True):
    """Is comment B in the subtree rooted at comment A?"""
    posts = thread["posts"]
    post_lookup = thread["post_lookup"]
    all_ids = [p["post_id"] for p in posts]

    if len(all_ids) < 3:
        return None

    for _ in range(30):
        a, b = random.sample(all_ids, 2)
        in_sub = is_in_subtree(a, b, post_lookup)
        if positive and in_sub and a != b:
            return {
                "task": "within_subtree",
                "question": f"Is comment {b} in the subtree rooted at comment {a}?",
                "answer": "Yes",
                "comment_a": a,
                "comment_b": b,
            }
        elif not positive and not in_sub:
            return {
                "task": "within_subtree",
                "question": f"Is comment {b} in the subtree rooted at comment {a}?",
                "answer": "No",
                "comment_a": a,
                "comment_b": b,
            }
    return None


def gen_same_level(thread, positive=True):
    """Are A and B at the same depth?"""
    posts = thread["posts"]
    depth_lookup = thread["depth_lookup"]
    all_ids = [p["post_id"] for p in posts]

    if len(all_ids) < 3:
        return None

    for _ in range(30):
        a, b = random.sample(all_ids, 2)
        same = depth_lookup.get(a, 0) == depth_lookup.get(b, 0)
        if positive and same:
            return {
                "task": "same_level",
                "question": f"Are comments {a} and {b} at the same depth in the tree?",
                "answer": "Yes",
                "comment_a": a,
                "comment_b": b,
            }
        elif not positive and not same:
            return {
                "task": "same_level",
                "question": f"Are comments {a} and {b} at the same depth in the tree?",
                "answer": "No",
                "comment_a": a,
                "comment_b": b,
            }
    return None


def gen_num_children(thread, positive=True):
    """Does comment A have more than K direct replies?"""
    posts = thread["posts"]
    post_lookup = thread["post_lookup"]

    candidates = [(p["post_id"], len(p["children"])) for p in posts if p["post_id"] in post_lookup]
    if not candidates:
        return None

    pid, num_kids = random.choice(candidates)
    if num_kids == 0:
        k = 0
    else:
        k = random.randint(0, max(1, num_kids + 2))

    actual = num_kids > k
    if positive and actual:
        return {
            "task": "num_children",
            "question": f"Does comment {pid} have more than {k} direct replies?",
            "answer": "Yes",
            "comment_a": pid,
        }
    elif not positive and not actual:
        return {
            "task": "num_children",
            "question": f"Does comment {pid} have more than {k} direct replies?",
            "answer": "No",
            "comment_a": pid,
        }
    return None


def gen_is_leaf(thread, positive=True):
    """Is comment A a leaf node?"""
    posts = thread["posts"]
    leaves = [p["post_id"] for p in posts if len(p["children"]) == 0]
    non_leaves = [p["post_id"] for p in posts if len(p["children"]) > 0]

    if positive and leaves:
        pid = random.choice(leaves)
        return {
            "task": "is_leaf",
            "question": f"Is comment {pid} a leaf node (no replies)?",
            "answer": "Yes",
            "comment_a": pid,
        }
    elif not positive and non_leaves:
        pid = random.choice(non_leaves)
        return {
            "task": "is_leaf",
            "question": f"Is comment {pid} a leaf node (no replies)?",
            "answer": "No",
            "comment_a": pid,
        }
    return None


def gen_node_level(thread, positive=True):
    """Is comment A at depth greater than K?"""
    posts = thread["posts"]
    depth_lookup = thread["depth_lookup"]

    pid = random.choice([p["post_id"] for p in posts])
    depth = depth_lookup.get(pid, 0)
    k = random.randint(0, max(1, depth + 2))

    actual = depth > k
    if positive and actual:
        return {
            "task": "node_level",
            "question": f"Is comment {pid} at depth greater than {k}?",
            "answer": "Yes",
            "comment_a": pid,
        }
    elif not positive and not actual:
        return {
            "task": "node_level",
            "question": f"Is comment {pid} at depth greater than {k}?",
            "answer": "No",
            "comment_a": pid,
        }
    return None


TASK_GENERATORS = {
    "are_one_hop_neighbors": gen_are_one_hop,
    "are_two_hop_neighbors": gen_are_two_hop,
    "within_subtree": gen_within_subtree,
    "same_level": gen_same_level,
    "num_children": gen_num_children,
    "is_leaf": gen_is_leaf,
    "node_level": gen_node_level,
}


def serialize_thread_for_task(thread, post_lookup, depth_lookup):
    """Serialize thread posts with structural metadata (TreeTop-style)."""
    pieces = ["<THREAD> <REDDIT>"]
    for post in thread["posts"]:
        pid = post["post_id"]
        parent = post["parent_id"] or "none"
        depth = depth_lookup.get(pid, 0)
        role = "<ROOT>" if post["is_source"] else "<POST>"
        text = post["text"]
        pieces.append(f"{role} <{pid}, depth={depth}, parent={parent}> {text} <EOC>")
    return " ".join(pieces)


def _add_tree_metadata(ex, thread):
    """Add tree structure metadata to an example for TopRoPE feature computation."""
    post_lookup = thread["post_lookup"]
    depth_lookup = thread["depth_lookup"]
    visible_post_ids = [p["post_id"] for p in thread["posts"]]

    parent_lookup = {}
    chrono_rank_lookup = {}
    for p in thread["posts"]:
        pid = p["post_id"]
        parent_lookup[pid] = p.get("parent_id")
        chrono_rank_lookup[pid] = p.get("chrono_rank", 0)

    ex["visible_post_ids"] = visible_post_ids
    ex["parent_lookup"] = parent_lookup
    ex["depth_lookup"] = depth_lookup
    ex["chrono_rank_lookup"] = chrono_rank_lookup


def generate_examples(threads, examples_per_task=5000, seed=42):
    """Generate balanced structural task examples from threads."""
    random.seed(seed)
    all_examples = []

    for task_name, gen_fn in TASK_GENERATORS.items():
        positives = []
        negatives = []
        target = examples_per_task // 2

        # Shuffle threads for variety
        shuffled = list(threads)
        random.shuffle(shuffled)

        attempts = 0
        max_attempts = len(shuffled) * 10

        while (len(positives) < target or len(negatives) < target) and attempts < max_attempts:
            thread = random.choice(shuffled)
            attempts += 1

            if len(positives) < target:
                ex = gen_fn(thread, positive=True)
                if ex:
                    ex["thread_id"] = thread["thread_id"]
                    ex["serialized_thread"] = serialize_thread_for_task(
                        thread, thread["post_lookup"], thread["depth_lookup"]
                    )
                    _add_tree_metadata(ex, thread)
                    positives.append(ex)

            if len(negatives) < target:
                ex = gen_fn(thread, positive=False)
                if ex:
                    ex["thread_id"] = thread["thread_id"]
                    ex["serialized_thread"] = serialize_thread_for_task(
                        thread, thread["post_lookup"], thread["depth_lookup"]
                    )
                    _add_tree_metadata(ex, thread)
                    negatives.append(ex)

        examples = positives[:target] + negatives[:target]
        random.shuffle(examples)
        all_examples.extend(examples)
        print(f"  {task_name}: {len(positives[:target])} pos + {len(negatives[:target])} neg = {len(examples)}")

    random.shuffle(all_examples)
    return all_examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_threads", type=int, default=10000)
    parser.add_argument("--min_comments", type=int, default=3)
    parser.add_argument("--examples_per_task", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    submissions_path = PROJECT_ROOT / "GriefSupport_submissions.parquet"
    comments_path = PROJECT_ROOT / "GriefSupport_comments.parquet"
    output_dir = PROJECT_ROOT / "data" / "structural_tasks"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build thread trees
    threads = build_thread_trees(
        submissions_path, comments_path,
        min_comments=args.min_comments,
        max_threads=args.num_threads,
        seed=args.seed,
    )

    # Generate examples
    print(f"\nGenerating {args.examples_per_task} examples per task...")
    examples = generate_examples(threads, examples_per_task=args.examples_per_task, seed=args.seed)

    # Split 90/10 train/dev
    random.seed(args.seed)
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
        print(f"\n{split}: {len(exs)} examples -> {path}")

    # Manifest
    task_counts = defaultdict(int)
    for ex in examples:
        task_counts[ex["task"]] += 1

    manifest = {
        "num_threads": len(threads),
        "num_examples": len(examples),
        "examples_per_task": args.examples_per_task,
        "task_counts": dict(task_counts),
        "train_count": len(train_examples),
        "dev_count": len(dev_examples),
        "tasks": list(TASK_GENERATORS.keys()),
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nDone! {len(examples)} total examples across {len(TASK_GENERATORS)} tasks")


if __name__ == "__main__":
    main()
