///|
/// Maintains a fixed-capacity max-heap of the `k` smallest distances seen so far.
fn heap_sift_down(heap : Array[Double], size : Int32, start : Int32) -> Unit {
  let mut idx = start
  while true {
    let left = idx * 2 + 1
    if left >= size {
      break
    }
    let right = left + 1
    let mut largest = left
    if right < size && heap[right] > heap[left] {
      largest = right
    }
    if heap[largest] > heap[idx] {
      let tmp = heap[idx]
      heap[idx] = heap[largest]
      heap[largest] = tmp
      idx = largest
    } else {
      break
    }
  }
}

///|
fn heap_sift_up(heap : Array[Double], start : Int32) -> Unit {
  let mut idx = start
  while idx > 0 {
    let parent = (idx - 1) / 2
    if heap[idx] > heap[parent] {
      let tmp = heap[idx]
      heap[idx] = heap[parent]
      heap[parent] = tmp
      idx = parent
    } else {
      break
    }
  }
}

///|
/// Pushes a candidate distance into a bounded max-heap of capacity `k`.
fn bounded_k_push(
  heap : Array[Double],
  count : Int32,
  k : Int32,
  val : Double,
) -> Int32 {
  if count < k {
    heap[count] = val
    heap_sift_up(heap, count)
    count + 1
  } else if val < heap[0] {
    heap[0] = val
    heap_sift_down(heap, k, 0)
    k
  } else {
    k
  }
}

///|
/// Computes exact k-th nearest neighbor core distances (including self at distance 0) from feature vectors.
fn compute_core_distances_features(
  points : Array[Array[Double]],
  k : Int32,
  metric : Metric,
) -> (Array[Double], Int64) {
  let n = points.length()
  let core = Array::make(n, 0.0)
  if k <= 1 {
    return (core, 0L)
  }
  let heap = Array::make(k, 0.0)
  let mut evals = 0L
  for i = 0; i < n; i = i + 1 {
    let mut cnt = 0
    // Self is always at distance 0.0.
    cnt = bounded_k_push(heap, cnt, k, 0.0)
    let pi = points[i]
    for j = 0; j < n; j = j + 1 {
      if j == i {
        continue
      }
      let d = raw_distance(pi, points[j], metric)
      evals += 1L
      cnt = bounded_k_push(heap, cnt, k, d)
    }
    core[i] = heap[0]
  }
  (core, evals)
}

///|
/// Computes exact k-th nearest neighbor core distances (including self at distance 0) from a symmetric distance matrix.
fn compute_core_distances_precomputed(
  matrix : Array[Array[Double]],
  k : Int32,
) -> (Array[Double], Int64) {
  let n = matrix.length()
  let core = Array::make(n, 0.0)
  if k <= 1 {
    return (core, 0L)
  }
  let heap = Array::make(k, 0.0)
  let mut reads = 0L
  for i = 0; i < n; i = i + 1 {
    let mut cnt = 0
    let row = matrix[i]
    for j = 0; j < n; j = j + 1 {
      let d = if i == j { 0.0 } else { 0.5 * (row[j] + matrix[j][i]) }
      cnt = bounded_k_push(heap, cnt, k, d)
      reads += 1L
    }
    core[i] = heap[0]
  }
  (core, reads)
}

///|
/// Computes mutual reachability distance max(core[u], core[v], d(u, v) / alpha).
fn mutual_reachability(
  core_u : Double,
  core_v : Double,
  raw_dist : Double,
  inv_alpha : Double,
) -> Double {
  let scaled = raw_dist * inv_alpha
  let m = if core_u >= core_v { core_u } else { core_v }
  if scaled >= m {
    scaled
  } else {
    m
  }
}

///|
/// Builds the exact mutual reachability MST using O(n)-memory implicit Prim's algorithm over feature vectors.
/// Uses exact core-distance lower-bound pruning (if max(core[u], core[w]) > min_edge[w], raw distance is skipped).
fn build_mst_prim_features(
  points : Array[Array[Double]],
  core : Array[Double],
  metric : Metric,
  alpha : Double,
) -> (Array[MstEdge], Int64) {
  let n = points.length()
  if n <= 1 {
    return ([], 0L)
  }
  let inv_alpha = 1.0 / alpha
  let inf = 1.0 / 0.0
  let in_tree = Array::make(n, false)
  let min_edge = Array::make(n, inf)
  let parent = Array::make(n, -1)
  let edges : Array[MstEdge] = Array(capacity=n - 1)
  let mut evals = 0L

  in_tree[0] = true
  let p0 = points[0]
  let c0 = core[0]
  for v = 1; v < n; v = v + 1 {
    let d = raw_distance(p0, points[v], metric)
    evals += 1L
    min_edge[v] = mutual_reachability(c0, core[v], d, inv_alpha)
    parent[v] = 0
  }

  for _step = 0; _step < n - 1; _step = _step + 1 {
    let mut best_v = -1
    let mut best_w = inf
    let mut best_p = n
    for v = 0; v < n; v = v + 1 {
      if in_tree[v] {
        continue
      }
      let w = min_edge[v]
      let p = parent[v]
      if best_v == -1 ||
        w < best_w ||
        (w == best_w && (p < best_p || (p == best_p && v < best_v))) {
        best_v = v
        best_w = w
        best_p = p
      }
    }
    in_tree[best_v] = true
    let u_id = if best_p < best_v { best_p } else { best_v }
    let v_id = if best_p < best_v { best_v } else { best_p }
    edges.push({ u: u_id, v: v_id, weight: best_w, })

    let pb = points[best_v]
    let cb = core[best_v]
    for w = 0; w < n; w = w + 1 {
      if in_tree[w] {
        continue
      }
      let cur_min = min_edge[w]
      // Exact lower bound: mreach(best_v, w) >= max(cb, core[w]); equal-weight ties require best_v < parent[w].
      let core_lb = if cb >= core[w] { cb } else { core[w] }
      if core_lb > cur_min || (core_lb == cur_min && best_v >= parent[w]) {
        continue
      }
      let d = raw_distance(pb, points[w], metric)
      evals += 1L
      let mr = mutual_reachability(cb, core[w], d, inv_alpha)
      if mr < cur_min || (mr == cur_min && best_v < parent[w]) {
        min_edge[w] = mr
        parent[w] = best_v
      }
    }
  }
  (edges, evals)
}

///|
/// Builds the exact mutual reachability MST using O(n)-memory Prim's algorithm over a symmetric distance matrix.
fn build_mst_prim_precomputed(
  matrix : Array[Array[Double]],
  core : Array[Double],
  alpha : Double,
) -> (Array[MstEdge], Int64) {
  let n = matrix.length()
  if n <= 1 {
    return ([], 0L)
  }
  let inv_alpha = 1.0 / alpha
  let inf = 1.0 / 0.0
  let in_tree = Array::make(n, false)
  let min_edge = Array::make(n, inf)
  let parent = Array::make(n, -1)
  let edges : Array[MstEdge] = Array(capacity=n - 1)
  let mut reads = 0L

  in_tree[0] = true
  let row0 = matrix[0]
  let c0 = core[0]
  for v = 1; v < n; v = v + 1 {
    let d0v = 0.5 * (row0[v] + matrix[v][0])
    min_edge[v] = mutual_reachability(c0, core[v], d0v, inv_alpha)
    reads += 1L
    parent[v] = 0
  }

  for _step = 0; _step < n - 1; _step = _step + 1 {
    let mut best_v = -1
    let mut best_w = inf
    let mut best_p = n
    for v = 0; v < n; v = v + 1 {
      if in_tree[v] {
        continue
      }
      let w = min_edge[v]
      let p = parent[v]
      if best_v == -1 ||
        w < best_w ||
        (w == best_w && (p < best_p || (p == best_p && v < best_v))) {
        best_v = v
        best_w = w
        best_p = p
      }
    }
    in_tree[best_v] = true
    let u_id = if best_p < best_v { best_p } else { best_v }
    let v_id = if best_p < best_v { best_v } else { best_p }
    edges.push({ u: u_id, v: v_id, weight: best_w, })

    let row_b = matrix[best_v]
    let cb = core[best_v]
    for w = 0; w < n; w = w + 1 {
      if in_tree[w] {
        continue
      }
      let cur_min = min_edge[w]
      let core_lb = if cb >= core[w] { cb } else { core[w] }
      if core_lb > cur_min || (core_lb == cur_min && best_v >= parent[w]) {
        continue
      }
      let dbw = 0.5 * (row_b[w] + matrix[w][best_v])
      let mr = mutual_reachability(cb, core[w], dbw, inv_alpha)
      reads += 1L
      if mr < cur_min || (mr == cur_min && best_v < parent[w]) {
        min_edge[w] = mr
        parent[w] = best_v
      }
    }
  }
  (edges, reads)
}
