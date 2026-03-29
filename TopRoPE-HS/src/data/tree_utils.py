"""Tree structure utilities: LCA, tree distance, direction, bucketing."""

import torch


def get_ancestor_set(post_id, parent_lookup):
    """Return the set of all ancestor post_ids (including self)."""
    ancestors = set()
    curr = post_id
    while curr is not None:
        if curr in ancestors:
            break  # cycle guard
        ancestors.add(curr)
        curr = parent_lookup.get(curr)
    return ancestors


def find_lca(post_a, post_b, parent_lookup):
    """Find the lowest common ancestor of two posts."""
    ancestors_a = get_ancestor_set(post_a, parent_lookup)
    curr = post_b
    while curr is not None:
        if curr in ancestors_a:
            return curr
        curr = parent_lookup.get(curr)
    return None


def tree_distance(post_a, post_b, parent_lookup, depth_lookup):
    """Compute tree distance between two posts."""
    if post_a == post_b:
        return 0
    lca = find_lca(post_a, post_b, parent_lookup)
    if lca is None:
        return 0
    return depth_lookup[post_a] + depth_lookup[post_b] - 2 * depth_lookup[lca]


def direction_type(post_a, post_b, parent_lookup):
    """
    Compute direction type between two posts.
    0: same post
    1: a is ancestor of b
    2: b is ancestor of a
    3: unrelated
    """
    if post_a == post_b:
        return 0
    # check if a is ancestor of b
    ancestors_b = get_ancestor_set(post_b, parent_lookup)
    if post_a in ancestors_b:
        return 1
    # check if b is ancestor of a
    ancestors_a = get_ancestor_set(post_a, parent_lookup)
    if post_b in ancestors_a:
        return 2
    return 3


def bucket_tree_distance(dist):
    """Bucket tree distance into 6 buckets (matching JC's scheme)."""
    if dist <= 2:
        return dist        # 0, 1, 2
    elif dist <= 4:
        return 3
    elif dist <= 8:
        return 4
    else:
        return 5


def bucket_order_gap(gap):
    """Bucket absolute chronological order gap into 8 buckets (matching JC's scheme)."""
    gap = abs(gap)
    if gap <= 2:
        return gap          # 0, 1, 2
    elif gap <= 4:
        return 3
    elif gap <= 8:
        return 4
    elif gap <= 16:
        return 5
    elif gap <= 32:
        return 6
    else:
        return 7


def build_comment_pair_features(ordered_post_ids, parent_lookup, depth_lookup, chrono_rank_lookup):
    """
    Build pairwise tree features for a list of posts.

    Returns:
        tree_distance_buckets: [N, N] tensor of bucketed tree distances
        direction_ids: [N, N] tensor of direction types
        order_gap_buckets: [N, N] tensor of bucketed order gaps
    """
    n = len(ordered_post_ids)
    tree_dist_buckets = torch.zeros(n, n, dtype=torch.long)
    dir_ids = torch.zeros(n, n, dtype=torch.long)
    order_gaps = torch.zeros(n, n, dtype=torch.long)

    for i, pid_i in enumerate(ordered_post_ids):
        for j, pid_j in enumerate(ordered_post_ids):
            dist = tree_distance(pid_i, pid_j, parent_lookup, depth_lookup)
            tree_dist_buckets[i, j] = bucket_tree_distance(dist)
            dir_ids[i, j] = direction_type(pid_i, pid_j, parent_lookup)
            gap = chrono_rank_lookup[pid_i] - chrono_rank_lookup[pid_j]
            order_gaps[i, j] = bucket_order_gap(gap)

    return tree_dist_buckets, dir_ids, order_gaps
