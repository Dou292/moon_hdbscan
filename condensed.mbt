///|
/// Iteratively collects all leaf point indices (< n) inside a single-linkage subtree.
fn collect_subtree_leaves(
  root : Int32,
  n : Int32,
  linkage : Array[LinkageStep],
) -> Array[Int32] {
  let leaves : Array[Int32] = []
  let stack : Array[Int32] = [root]
  while !stack.is_empty() {
    let node = stack.pop().unwrap()
    if node < n {
      leaves.push(node)
    } else {
      let step = linkage[node - n]
      stack.push(step.right)
      stack.push(step.left)
    }
  }
  leaves
}

///|
/// Returns the subtree size of a single-linkage node (1 for leaves < n).
fn linkage_node_size(
  node : Int32,
  n : Int32,
  linkage : Array[LinkageStep],
) -> Int32 {
  if node < n {
    1
  } else {
    linkage[node - n].size
  }
}

///|
/// Converts a distance into density lambda = 1 / d (or +inf when d == 0.0).
fn distance_to_lambda(dist : Double) -> Double {
  if dist > 0.0 {
    1.0 / dist
  } else {
    1.0 / 0.0
  }
}

///|
/// Condenses the single-linkage hierarchy into a cluster tree using `min_cluster_size`.
/// Returns `(entries, num_clusters)` where cluster IDs occupy `[n, n + num_clusters - 1]`.
fn build_condensed_tree(
  n : Int32,
  linkage : Array[LinkageStep],
  min_cluster_size : Int32,
) -> (Array[CondensedEntry], Int32) {
  let entries : Array[CondensedEntry] = []
  if n == 0 {
    return (entries, 0)
  }
  // If fewer than min_cluster_size total points exist, all points fall out of root at lambda 0.
  if n < min_cluster_size {
    for p = 0; p < n; p = p + 1 {
      entries.push({ parent: n, child: p, lambda_val: 0.0, child_size: 1, })
    }
    return (entries, 1)
  }

  let root_sl = 2 * n - 2
  let mut next_cid = n + 1
  // Iterative BFS queue storing (single_linkage_node, condensed_cluster_id).
  let q_node : Array[Int32] = [root_sl]
  let q_cid : Array[Int32] = [n]
  let mut head = 0

  while head < q_node.length() {
    let node = q_node[head]
    let cid = q_cid[head]
    head += 1

    if node < n {
      entries.push({ parent: cid, child: node, lambda_val: 0.0, child_size: 1, })
      continue
    }

    let step = linkage[node - n]
    let lam = distance_to_lambda(step.distance)
    let left_size = linkage_node_size(step.left, n, linkage)
    let right_size = linkage_node_size(step.right, n, linkage)

    if left_size >= min_cluster_size && right_size >= min_cluster_size {
      let c_left = next_cid
      next_cid += 1
      let c_right = next_cid
      next_cid += 1
      entries.push({
        parent: cid,
        child: c_left,
        lambda_val: lam,
        child_size: left_size,
      })
      entries.push({
        parent: cid,
        child: c_right,
        lambda_val: lam,
        child_size: right_size,
      })
      q_node.push(step.left)
      q_cid.push(c_left)
      q_node.push(step.right)
      q_cid.push(c_right)
    } else if left_size < min_cluster_size && right_size < min_cluster_size {
      let left_leaves = collect_subtree_leaves(step.left, n, linkage)
      for p in left_leaves {
        entries.push({ parent: cid, child: p, lambda_val: lam, child_size: 1, })
      }
      let right_leaves = collect_subtree_leaves(step.right, n, linkage)
      for p in right_leaves {
        entries.push({ parent: cid, child: p, lambda_val: lam, child_size: 1, })
      }
    } else if left_size >= min_cluster_size {
      let right_leaves = collect_subtree_leaves(step.right, n, linkage)
      for p in right_leaves {
        entries.push({ parent: cid, child: p, lambda_val: lam, child_size: 1, })
      }
      q_node.push(step.left)
      q_cid.push(cid)
    } else {
      let left_leaves = collect_subtree_leaves(step.left, n, linkage)
      for p in left_leaves {
        entries.push({ parent: cid, child: p, lambda_val: lam, child_size: 1, })
      }
      q_node.push(step.right)
      q_cid.push(cid)
    }
  }

  (entries, next_cid - n)
}
