///|
/// Extraction result containing flat labels, membership probabilities, persistence, and selected cluster IDs.
priv struct ExtractionResult {
  n_clusters : Int32
  labels : Array[Int32]
  probabilities : Array[Double]
  cluster_persistence : Array[Double]
  selected_cluster_ids : Array[Int32]
  selected_birth_lambdas : Array[Double]
  selected_max_lambdas : Array[Double]
}

///|
/// Safe non-negative lambda difference avoiding `inf - inf = NaN`.
fn safe_lambda_delta(lam : Double, birth : Double) -> Double {
  if lam == birth {
    0.0
  } else if lam.is_inf() && !birth.is_inf() {
    1.0 / 0.0
  } else if birth.is_inf() {
    0.0
  } else {
    let diff = lam - birth
    if diff < 0.0 {
      0.0
    } else {
      diff
    }
  }
}

///|
/// Extracts clusters, labels, membership probabilities, and persistence from the condensed tree.
fn extract_clusters(
  n : Int32,
  entries : Array[CondensedEntry],
  num_clusters : Int32,
  cfg : Config,
) -> ExtractionResult {
  if n == 0 || num_clusters == 0 {
    return {
      n_clusters: 0,
      labels: Array::make(n, -1),
      probabilities: Array::make(n, 0.0),
      cluster_persistence: [],
      selected_cluster_ids: [],
      selected_birth_lambdas: [],
      selected_max_lambdas: [],
    }
  }

  let inf = 1.0 / 0.0
  // Cluster IDs are indexed locally as `idx = cid - n` in `0 .. num_clusters - 1`.
  let birth_lambda = Array::make(num_clusters, inf)
  let cluster_size = Array::make(num_clusters, 0)
  let parent_cluster = Array::make(num_clusters, -1)
  let child_clusters : Array[Array[Int32]] = Array::makei(num_clusters, fn(_) {
    []
  })
  let direct_parent_of_point = Array::make(n, n)
  let point_lambda = Array::make(n, 0.0)
  let max_direct_entry_lambda = Array::make(num_clusters, 0.0)
  let max_subtree_lambda = Array::make(num_clusters, 0.0)

  cluster_size[0] = n

  // Pass 1: record tree topology, cluster birth lambdas, point fallout lambdas, and root birth lambda.
  for entry in entries {
    let p_idx = entry.parent - n
    if entry.lambda_val > max_direct_entry_lambda[p_idx] {
      max_direct_entry_lambda[p_idx] = entry.lambda_val
    }
    if entry.child >= n {
      let c_idx = entry.child - n
      parent_cluster[c_idx] = p_idx
      child_clusters[p_idx].push(c_idx)
      birth_lambda[c_idx] = entry.lambda_val
      cluster_size[c_idx] = entry.child_size
    } else {
      let pt = entry.child
      direct_parent_of_point[pt] = p_idx
      point_lambda[pt] = entry.lambda_val
    }
    if p_idx == 0 && entry.lambda_val < birth_lambda[0] {
      birth_lambda[0] = entry.lambda_val
    }
    if entry.lambda_val > max_subtree_lambda[p_idx] {
      max_subtree_lambda[p_idx] = entry.lambda_val
    }
  }
  if birth_lambda[0].is_inf() {
    birth_lambda[0] = 0.0
  }

  // Propagate max_subtree_lambda bottom-up (child IDs are strictly larger than parent IDs).
  for idx = num_clusters - 1; idx >= 1; idx = idx - 1 {
    let p = parent_cluster[idx]
    if p >= 0 && max_subtree_lambda[idx] > max_subtree_lambda[p] {
      max_subtree_lambda[p] = max_subtree_lambda[idx]
    }
  }

  // Pass 2: compute EOM stability S(C) = sum_{e=(C -> child)} child_size * (lambda - birth(C)).
  // To stay finite if duplicate points cause lambda = +inf while birth is finite, compute finite-capped
  // stability if any finite lambda exists, matching standard numerical safety.
  let mut max_finite_lam = 0.0
  for entry in entries {
    if !entry.lambda_val.is_inf() && entry.lambda_val > max_finite_lam {
      max_finite_lam = entry.lambda_val
    }
  }

  let stability = Array::make(num_clusters, 0.0)
  for entry in entries {
    let p_idx = entry.parent - n
    let b = birth_lambda[p_idx]
    let eff_lam = if entry.lambda_val.is_inf() && !b.is_inf() {
      if max_finite_lam > b {
        max_finite_lam * 2.0 + 1.0
      } else {
        b + 1.0
      }
    } else {
      entry.lambda_val
    }
    let delta = safe_lambda_delta(eff_lam, b)
    stability[p_idx] += entry.child_size.to_double() * delta
  }

  // Pass 3: cluster selection (Eom or Leaf).
  let selected = Array::make(num_clusters, false)
  let dp_stability = Array::make(num_clusters, 0.0)

  // Determine whether a cluster is eligible under max_cluster_size.
  let is_size_allowed = fn(idx : Int32) -> Bool {
    match cfg.max_cluster_size {
      Some(limit) => cluster_size[idx] <= limit
      None => true
    }
  }

  // Special case: condensed tree has only the root cluster (no valid splits).
  if num_clusters == 1 {
    if cfg.allow_single_cluster &&
      is_size_allowed(0) &&
      n >= cfg.min_cluster_size {
      selected[0] = true
    }
  } else {
    match cfg.selection_method {
      Leaf =>
        for idx = 1; idx < num_clusters; idx = idx + 1 {
          if child_clusters[idx].is_empty() && is_size_allowed(idx) {
            selected[idx] = true
          }
        }
      Eom =>
        // Initialize leaves.
        for idx = num_clusters - 1; idx >= 0; idx = idx - 1 {
          if idx == 0 && !cfg.allow_single_cluster {
            continue
          }
          if child_clusters[idx].is_empty() {
            if is_size_allowed(idx) {
              selected[idx] = true
              dp_stability[idx] = stability[idx]
            } else {
              dp_stability[idx] = 0.0
            }
          } else {
            let mut subtree_sum = 0.0
            for ch in child_clusters[idx] {
              subtree_sum += dp_stability[ch]
            }
            let own_stab = if is_size_allowed(idx) {
              stability[idx]
            } else {
              0.0
            }
            if is_size_allowed(idx) && own_stab > subtree_sum {
              selected[idx] = true
              dp_stability[idx] = own_stab
              // Deselect all descendants of idx.
              let stack : Array[Int32] = []
              for ch in child_clusters[idx] {
                stack.push(ch)
              }
              while !stack.is_empty() {
                let d = stack.pop().unwrap()
                selected[d] = false
                for gch in child_clusters[d] {
                  stack.push(gch)
                }
              }
            } else {
              dp_stability[idx] = subtree_sum
            }
          }
        }
    }
  }

  // Pass 4: optional cluster_selection_epsilon merging (Malzer & Baum 2020).
  if cfg.cluster_selection_epsilon > 0.0 && num_clusters > 1 {
    let eps_lam = 1.0 / cfg.cluster_selection_epsilon
    let merged_selected = Array::make(num_clusters, false)
    for idx = 0; idx < num_clusters; idx = idx + 1 {
      if !selected[idx] {
        continue
      }
      let mut cur = idx
      // Climb while the split forming `cur` occurred at distance < epsilon (lambda > 1/epsilon).
      while cur > 0 && birth_lambda[cur] > eps_lam {
        let p = parent_cluster[cur]
        if p < 0 {
          break
        }
        if p == 0 && !cfg.allow_single_cluster {
          break
        }
        if !is_size_allowed(p) {
          break
        }
        cur = p
      }
      merged_selected[cur] = true
    }
    // Ensure antichain property: if an ancestor is selected, deselect any descendant.
    for idx = 0; idx < num_clusters; idx = idx + 1 {
      if merged_selected[idx] {
        let stack : Array[Int32] = []
        for ch in child_clusters[idx] {
          stack.push(ch)
        }
        while !stack.is_empty() {
          let d = stack.pop().unwrap()
          merged_selected[d] = false
          for gch in child_clusters[d] {
            stack.push(gch)
          }
        }
      }
    }
    for idx = 0; idx < num_clusters; idx = idx + 1 {
      selected[idx] = merged_selected[idx]
    }
  }

  // Pass 5: assign consecutive labels 0..K-1 to selected clusters in ascending ID order.
  let cluster_label = Array::make(num_clusters, -1)
  let selected_ids : Array[Int32] = []
  let selected_births : Array[Double] = []
  let selected_max_lams : Array[Double] = []
  let persistence : Array[Double] = []
  let mut k_count = 0
  let eps_cutoff_lam = if cfg.cluster_selection_epsilon > 0.0 {
    1.0 / cfg.cluster_selection_epsilon
  } else {
    0.0
  }
  for idx = 0; idx < num_clusters; idx = idx + 1 {
    if selected[idx] {
      cluster_label[idx] = k_count
      selected_ids.push(n + idx)
      let eff_birth = if idx == 0 {
        if cfg.cluster_selection_epsilon > 0.0 {
          eps_cutoff_lam
        } else {
          max_direct_entry_lambda[0]
        }
      } else if cfg.cluster_selection_epsilon > 0.0 &&
        eps_cutoff_lam < birth_lambda[idx] {
        eps_cutoff_lam
      } else {
        birth_lambda[idx]
      }
      selected_births.push(eff_birth)
      selected_max_lams.push(max_direct_entry_lambda[idx])
      let max_l = max_subtree_lambda[idx]
      let pers = if max_l.is_inf() && birth_lambda[idx].is_inf() {
        0.0
      } else if max_l.is_inf() {
        1.0
      } else {
        let raw = safe_lambda_delta(max_l, birth_lambda[idx])
        if max_l > 0.0 {
          raw / max_l
        } else {
          0.0
        }
      }
      persistence.push(pers)
      k_count += 1
    }
  }

  // Pass 6: label every point and compute membership probabilities.
  // A selected cluster C lives up to max_direct_entry_lambda[C] (the max lambda of all direct
  // children of C, including both point fallouts and child cluster splits), matching Campello et al. / scikit-learn.
  let labels = Array::make(n, -1)
  let probabilities = Array::make(n, 0.0)
  let single_cluster_eps_lam = if cfg.cluster_selection_epsilon > 0.0 {
    1.0 / cfg.cluster_selection_epsilon
  } else {
    0.0
  }

  for p = 0; p < n; p = p + 1 {
    let mut cur = direct_parent_of_point[p]
    let mut found = -1
    while cur >= 0 {
      if selected[cur] {
        found = cur
        break
      }
      cur = parent_cluster[cur]
    }
    if found < 0 {
      labels[p] = -1
      probabilities[p] = 0.0
    } else {
      // When the root cluster (0) is selected via allow_single_cluster, points falling out
      // below the root cutoff (1/epsilon when epsilon > 0, else max_direct_entry_lambda[0]) are noise.
      if found == 0 {
        let root_cutoff = if cfg.cluster_selection_epsilon > 0.0 {
          single_cluster_eps_lam
        } else {
          max_direct_entry_lambda[0]
        }
        if point_lambda[p] < root_cutoff {
          labels[p] = -1
          probabilities[p] = 0.0
          continue
        }
      }
      labels[p] = cluster_label[found]
      let plam = point_lambda[p]
      let max_l = max_direct_entry_lambda[found]
      if max_l == 0.0 {
        probabilities[p] = 1.0
      } else if plam.is_inf() {
        probabilities[p] = 1.0
      } else if max_l.is_inf() {
        probabilities[p] = if plam >= max_l { 1.0 } else { 0.0 }
      } else {
        let ratio = plam / max_l
        probabilities[p] = if ratio > 1.0 {
          1.0
        } else if ratio < 0.0 {
          0.0
        } else {
          ratio
        }
      }
    }
  }

  {
    n_clusters: k_count,
    labels,
    probabilities,
    cluster_persistence: persistence,
    selected_cluster_ids: selected_ids,
    selected_birth_lambdas: selected_births,
    selected_max_lambdas: selected_max_lams,
  }
}

///|
/// Computes arithmetic centroids for each extracted cluster `0..K-1`.
fn compute_centroids(
  points : Array[Array[Double]],
  labels : Array[Int32],
  n_clusters : Int32,
  d : Int32,
) -> Array[Array[Double]] {
  let centroids : Array[Array[Double]] = Array::makei(n_clusters, fn(_) {
    Array::make(d, 0.0)
  })
  let counts = Array::make(n_clusters, 0)
  for i = 0; i < points.length(); i = i + 1 {
    let lbl = labels[i]
    if lbl >= 0 && lbl < n_clusters {
      counts[lbl] += 1
      let row = points[i]
      let c = centroids[lbl]
      for j = 0; j < d; j = j + 1 {
        c[j] += row[j]
      }
    }
  }
  for k = 0; k < n_clusters; k = k + 1 {
    if counts[k] > 0 {
      let inv = 1.0 / counts[k].to_double()
      let c = centroids[k]
      for j = 0; j < d; j = j + 1 {
        c[j] = c[j] * inv
      }
    }
  }
  centroids
}

///|
/// Computes exact intra-cluster medoid index for each cluster `0..K-1` from feature vectors.
fn compute_medoids_features(
  points : Array[Array[Double]],
  labels : Array[Int32],
  probabilities : Array[Double],
  n_clusters : Int32,
  metric : Metric,
) -> Array[Int32] {
  let members : Array[Array[Int32]] = Array::makei(n_clusters, fn(_) { [] })
  for i = 0; i < labels.length(); i = i + 1 {
    let lbl = labels[i]
    if lbl >= 0 && lbl < n_clusters {
      members[lbl].push(i)
    }
  }
  let medoids = Array::make(n_clusters, -1)
  for k = 0; k < n_clusters; k = k + 1 {
    let m = members[k]
    if m.is_empty() {
      continue
    }
    if m.length() == 1 {
      medoids[k] = m[0]
      continue
    }
    // Exact O(|C|^2) medoid for moderate cluster sizes; highest-probability exemplar for very large clusters.
    if m.length() <= 2000 {
      let mut best_idx = m[0]
      let mut best_sum = 1.0 / 0.0
      for a = 0; a < m.length(); a = a + 1 {
        let ia = m[a]
        let pa = points[ia]
        let mut s = 0.0
        for b = 0; b < m.length(); b = b + 1 {
          if a != b {
            s += raw_distance(pa, points[m[b]], metric)
          }
        }
        if s < best_sum || (s == best_sum && ia < best_idx) {
          best_sum = s
          best_idx = ia
        }
      }
      medoids[k] = best_idx
    } else {
      let mut best_idx = m[0]
      let mut best_prob = probabilities[m[0]]
      for a = 1; a < m.length(); a = a + 1 {
        let ia = m[a]
        let pr = probabilities[ia]
        if pr > best_prob || (pr == best_prob && ia < best_idx) {
          best_prob = pr
          best_idx = ia
        }
      }
      medoids[k] = best_idx
    }
  }
  medoids
}

///|
/// Computes exact intra-cluster medoid index for each cluster `0..K-1` from a precomputed distance matrix.
fn compute_medoids_precomputed(
  matrix : Array[Array[Double]],
  labels : Array[Int32],
  probabilities : Array[Double],
  n_clusters : Int32,
) -> Array[Int32] {
  let members : Array[Array[Int32]] = Array::makei(n_clusters, fn(_) { [] })
  for i = 0; i < labels.length(); i = i + 1 {
    let lbl = labels[i]
    if lbl >= 0 && lbl < n_clusters {
      members[lbl].push(i)
    }
  }
  let medoids = Array::make(n_clusters, -1)
  for k = 0; k < n_clusters; k = k + 1 {
    let m = members[k]
    if m.is_empty() {
      continue
    }
    if m.length() == 1 {
      medoids[k] = m[0]
      continue
    }
    if m.length() <= 2000 {
      let mut best_idx = m[0]
      let mut best_sum = 1.0 / 0.0
      for a = 0; a < m.length(); a = a + 1 {
        let ia = m[a]
        let row = matrix[ia]
        let mut s = 0.0
        for b = 0; b < m.length(); b = b + 1 {
          if a != b {
            s += row[m[b]]
          }
        }
        if s < best_sum || (s == best_sum && ia < best_idx) {
          best_sum = s
          best_idx = ia
        }
      }
      medoids[k] = best_idx
    } else {
      let mut best_idx = m[0]
      let mut best_prob = probabilities[m[0]]
      for a = 1; a < m.length(); a = a + 1 {
        let ia = m[a]
        let pr = probabilities[ia]
        if pr > best_prob || (pr == best_prob && ia < best_idx) {
          best_prob = pr
          best_idx = ia
        }
      }
      medoids[k] = best_idx
    }
  }
  medoids
}
