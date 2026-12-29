///|
/// Computes GLOSH (Global-Local Outlier Scores from Hierarchies, Campello et al. 2015)
/// in O(N + |tree|) directly from the condensed cluster tree.
/// Every returned score is finite and lies in `[0.0, 1.0]`.
fn compute_glosh_scores(
  n : Int32,
  entries : Array[CondensedEntry],
  num_clusters : Int32,
) -> Array[Double] {
  if n == 0 || num_clusters == 0 {
    return Array::make(n, 0.0)
  }
  let parent_cluster = Array::make(num_clusters, -1)
  let direct_parent_of_point = Array::make(n, 0)
  let point_lambda = Array::make(n, 0.0)
  let max_subtree_lambda = Array::make(num_clusters, 0.0)

  for entry in entries {
    let p_idx = entry.parent - n
    if entry.child >= n {
      let c_idx = entry.child - n
      parent_cluster[c_idx] = p_idx
    } else {
      direct_parent_of_point[entry.child] = p_idx
      point_lambda[entry.child] = entry.lambda_val
    }
    if entry.lambda_val > max_subtree_lambda[p_idx] {
      max_subtree_lambda[p_idx] = entry.lambda_val
    }
  }

  // Propagate maximum subtree lambda bottom-up (cluster IDs were assigned in BFS order).
  for idx = num_clusters - 1; idx >= 1; idx = idx - 1 {
    let p = parent_cluster[idx]
    if p >= 0 && max_subtree_lambda[idx] > max_subtree_lambda[p] {
      max_subtree_lambda[p] = max_subtree_lambda[idx]
    }
  }

  let scores = Array::make(n, 0.0)
  for pt = 0; pt < n; pt = pt + 1 {
    let lam_x = point_lambda[pt]
    let lam_max = max_subtree_lambda[direct_parent_of_point[pt]]
    if lam_x.is_inf() {
      scores[pt] = 0.0
    } else if lam_max.is_inf() {
      scores[pt] = 1.0
    } else if lam_max <= 0.0 {
      scores[pt] = 0.0
    } else {
      let s = 1.0 - lam_x / lam_max
      scores[pt] = if s < 0.0 { 0.0 } else if s > 1.0 { 1.0 } else { s }
    }
  }
  scores
}

///|
/// Computes overflow-safe all-points core distance inside a cluster C (Moulavi et al. 2014, Def. 3):
/// a_ptscordist(o) = ( (1 / (|C| - 1)) * sum_{x != o} (1 / d(o, x))^D )^(-1 / D)
/// Factoring out d_min = min_{x != o} d(o, x) guarantees every ratio (d_min / d)^D lies in (0, 1].
fn compute_all_points_core_distances(
  points : Array[Array[Double]],
  members : Array[Int32],
  dim : Int32,
  metric : Metric,
) -> (Array[Double], Array[Array[Double]]) {
  let m = members.length()
  let core = Array::make(m, 0.0)
  let dists = Array::makei(m, fn(_) { Array::make(m, 0.0) })
  if m <= 1 {
    return (core, dists)
  }
  let d_dbl = dim.to_double()
  let inv_d = 1.0 / d_dbl
  let denom = (m - 1).to_double()

  // Precompute intra-cluster pairwise distances (symmetric m x m) once for both core distances and Prim MST.
  for i = 0; i < m; i = i + 1 {
    let pi = points[members[i]]
    for j = i + 1; j < m; j = j + 1 {
      let dij = raw_distance(pi, points[members[j]], metric)
      dists[i][j] = dij
      dists[j][i] = dij
    }
  }

  let inf = 1.0 / 0.0
  for i = 0; i < m; i = i + 1 {
    let row = dists[i]
    let mut d_min = inf
    for j = 0; j < m; j = j + 1 {
      if i != j && row[j] < d_min {
        d_min = row[j]
      }
    }
    if d_min <= 0.0 || d_min.is_inf() {
      core[i] = 0.0
      continue
    }
    let mut sum_pow = 0.0
    for j = 0; j < m; j = j + 1 {
      if i != j {
        let ratio = d_min / row[j]
        sum_pow += @math.pow(ratio, d_dbl)
      }
    }
    // (sum_pow / (m - 1))^(-1 / D) * d_min = d_min * ((m - 1) / sum_pow)^(1 / D)
    core[i] = d_min * @math.pow(denom / sum_pow, inv_d)
  }
  (core, dists)
}

///|
/// Computes cluster internal MST, internal nodes (degree >= 2), and DSC (Density Sparseness of Cluster)
/// by reusing the precomputed symmetric intra-cluster distance matrix `dists`.
fn cluster_dsc_and_internal_nodes(
  dists : Array[Array[Double]],
  apt_core : Array[Double],
) -> (Double, Array[Int32]) {
  let m = apt_core.length()
  if m <= 1 {
    return (0.0, Array::makei(m, fn(i) { i }))
  }
  let inf = 1.0 / 0.0
  let in_tree = Array::make(m, false)
  let min_w = Array::make(m, inf)
  let min_raw = Array::make(m, inf)
  let parent = Array::make(m, -1)
  let edge_u : Array[Int32] = Array(capacity=m - 1)
  let edge_v : Array[Int32] = Array(capacity=m - 1)
  let edge_w : Array[Double] = Array(capacity=m - 1)

  // Start Prim from the densest point (smallest apt_core, tie-broken by index) and break equal
  // mutual-reachability weights by smaller raw Euclidean/metric distance so internal MST nodes
  // are canonical and invariant to arbitrary tie-breaking.
  let mut root = 0
  for i = 1; i < m; i = i + 1 {
    if apt_core[i] < apt_core[root] {
      root = i
    }
  }

  in_tree[root] = true
  let row_root = dists[root]
  let c0 = apt_core[root]
  for v = 0; v < m; v = v + 1 {
    if v == root {
      continue
    }
    let d = row_root[v]
    min_w[v] = mutual_reachability(c0, apt_core[v], d, 1.0)
    min_raw[v] = d
    parent[v] = root
  }

  for _step = 0; _step < m - 1; _step = _step + 1 {
    let mut best_v = -1
    let mut best_w = inf
    let mut best_raw = inf
    for v = 0; v < m; v = v + 1 {
      if in_tree[v] {
        continue
      }
      if best_v == -1 ||
        min_w[v] < best_w ||
        (min_w[v] == best_w && min_raw[v] < best_raw) {
        best_v = v
        best_w = min_w[v]
        best_raw = min_raw[v]
      }
    }
    in_tree[best_v] = true
    edge_u.push(parent[best_v])
    edge_v.push(best_v)
    edge_w.push(best_w)

    let row_b = dists[best_v]
    let cb = apt_core[best_v]
    for w = 0; w < m; w = w + 1 {
      if in_tree[w] {
        continue
      }
      if cb > min_w[w] || apt_core[w] > min_w[w] {
        continue
      }
      let d = row_b[w]
      let mr = mutual_reachability(cb, apt_core[w], d, 1.0)
      if mr < min_w[w] || (mr == min_w[w] && d < min_raw[w]) {
        min_w[w] = mr
        min_raw[w] = d
        parent[w] = best_v
      }
    }
  }

  let degree = Array::make(m, 0)
  for e = 0; e < edge_u.length(); e = e + 1 {
    degree[edge_u[e]] += 1
    degree[edge_v[e]] += 1
  }

  let internal_nodes : Array[Int32] = []
  for i = 0; i < m; i = i + 1 {
    if degree[i] >= 2 {
      internal_nodes.push(i)
    }
  }

  let mut max_internal_edge = -1.0
  let mut max_any_edge = 0.0
  for e = 0; e < edge_w.length(); e = e + 1 {
    let w = edge_w[e]
    if w > max_any_edge {
      max_any_edge = w
    }
    if degree[edge_u[e]] >= 2 && degree[edge_v[e]] >= 2 {
      if w > max_internal_edge {
        max_internal_edge = w
      }
    }
  }

  let dsc = if max_internal_edge >= 0.0 {
    max_internal_edge
  } else {
    max_any_edge
  }
  let reps = if internal_nodes.is_empty() {
    Array::makei(m, fn(i) { i })
  } else {
    internal_nodes
  }
  (dsc, reps)
}

///|
/// Computes the Density-Based Clustering Validation index (DBCV, Moulavi et al. SDM 2014).
/// Returns a `DbcvReport` with global score in `[-1.0, 1.0]` (`defined = false` when fewer than
/// two clusters contain at least two points).
///
/// # Example
/// ```mbt check
/// test {
///   let pts = [
///     [0.0, 0.0],
///     [0.1, 0.0],
///     [0.0, 0.1],
///     [10.0, 10.0],
///     [10.1, 10.0],
///     [10.0, 10.1],
///   ]
///   let rep = @moon_hdbscan.dbcv(pts, [0, 0, 0, 1, 1, 1])
///   inspect(rep.defined, content="true")
///   inspect(rep.valid_clusters, content="2")
/// }
/// ```
pub fn dbcv(
  points : Array[Array[Double]],
  labels : Array[Int32],
  metric~ : Metric = Euclidean,
) -> DbcvReport raise HdbscanError {
  let n = points.length()
  if n == 0 {
    raise EmptyInput("points must be non-empty for DBCV")
  }
  if labels.length() != n {
    raise DimensionMismatch(
      "labels length (\{labels.length()}) does not match points length (\{n})",
    )
  }
  let d = points[0].length()
  if d == 0 {
    raise EmptyInput("feature vectors must have at least one dimension")
  }
  match metric {
    Minkowski(p) =>
      if p.is_nan() || p.is_inf() || p < 1.0 {
        raise InvalidParameter("Minkowski exponent p must be finite and >= 1.0")
      }
    _ => ()
  }
  for i = 0; i < n; i = i + 1 {
    if points[i].length() != d {
      raise DimensionMismatch(
        "row \{i} has length \{points[i].length()}, expected \{d}",
      )
    }
    for j = 0; j < d; j = j + 1 {
      let v = points[i][j]
      if v.is_nan() || v.is_inf() {
        raise NonFiniteValue("non-finite value at point \{i}, feature \{j}")
      }
    }
  }

  // Group non-negative cluster labels; collect distinct sorted cluster IDs.
  let mut noise_count = 0
  let label_set : Array[Int32] = []
  for lbl in labels {
    if lbl < 0 {
      noise_count += 1
    } else if !label_set.contains(lbl) {
      label_set.push(lbl)
    }
  }
  label_set.sort()

  let valid_labels : Array[Int32] = []
  let valid_members : Array[Array[Int32]] = []
  for lbl in label_set {
    let members : Array[Int32] = []
    for i = 0; i < n; i = i + 1 {
      if labels[i] == lbl {
        members.push(i)
      }
    }
    if members.length() >= 2 {
      valid_labels.push(lbl)
      valid_members.push(members)
    }
  }

  let k = valid_members.length()
  if k < 2 {
    return {
      defined: false,
      score: -1.0,
      valid_clusters: k,
      noise_count,
      cluster_labels: valid_labels,
      cluster_validity: [],
      dsc: [],
      dspc_min: [],
    }
  }

  let apt_cores : Array[Array[Double]] = Array(capacity=k)
  let dsc_arr : Array[Double] = Array(capacity=k)
  let internal_reps : Array[Array[Int32]] = Array(capacity=k)

  for c = 0; c < k; c = c + 1 {
    let members = valid_members[c]
    let (core, dists) = compute_all_points_core_distances(
      points, members, d, metric,
    )
    let (dsc_val, reps) = cluster_dsc_and_internal_nodes(dists, core)
    apt_cores.push(core)
    dsc_arr.push(dsc_val)
    internal_reps.push(reps)
  }

  let inf = 1.0 / 0.0
  let dspc_min = Array::make(k, inf)
  for a = 0; a < k; a = a + 1 {
    let mem_a = valid_members[a]
    let core_a = apt_cores[a]
    let reps_a = internal_reps[a]
    for b = a + 1; b < k; b = b + 1 {
      let mem_b = valid_members[b]
      let core_b = apt_cores[b]
      let reps_b = internal_reps[b]
      let mut min_sep = inf
      for ia in reps_a {
        let pa = points[mem_a[ia]]
        let ca = core_a[ia]
        for ib in reps_b {
          let cb = core_b[ib]
          if ca >= min_sep || cb >= min_sep {
            continue
          }
          let dist = raw_distance(pa, points[mem_b[ib]], metric)
          let mr = mutual_reachability(ca, cb, dist, 1.0)
          if mr < min_sep {
            min_sep = mr
          }
        }
      }
      if min_sep < dspc_min[a] {
        dspc_min[a] = min_sep
      }
      if min_sep < dspc_min[b] {
        dspc_min[b] = min_sep
      }
    }
  }

  let cluster_validity : Array[Double] = Array(capacity=k)
  let mut weighted_sum = 0.0
  let n_dbl = n.to_double()
  for c = 0; c < k; c = c + 1 {
    let s_i = dspc_min[c]
    let d_i = dsc_arr[c]
    let denom = if s_i >= d_i { s_i } else { d_i }
    let v_c = if denom <= 0.0 || denom.is_inf() {
      0.0
    } else {
      let raw = (s_i - d_i) / denom
      if raw < -1.0 {
        -1.0
      } else if raw > 1.0 {
        1.0
      } else {
        raw
      }
    }
    cluster_validity.push(v_c)
    weighted_sum += valid_members[c].length().to_double() / n_dbl * v_c
  }

  let final_score = if weighted_sum < -1.0 {
    -1.0
  } else if weighted_sum > 1.0 {
    1.0
  } else {
    weighted_sum
  }

  {
    defined: true,
    score: final_score,
    valid_clusters: k,
    noise_count,
    cluster_labels: valid_labels,
    cluster_validity,
    dsc: dsc_arr,
    dspc_min,
  }
}

///|
/// Convenience method computing the DBCV validation report directly on a feature-fitted `ClusterModel`.
pub fn ClusterModel::dbcv(self : ClusterModel) -> DbcvReport raise HdbscanError {
  if self.precomputed {
    raise ModelMismatch(
      "ClusterModel::dbcv requires a model fitted on feature vectors, not a precomputed distance matrix",
    )
  }
  dbcv(self.training_points, self.labels, metric=self.config.metric)
}
