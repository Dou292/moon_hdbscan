///|
/// Returns true if the distance metric supports exact axis-aligned bounding-box lower bounds.
fn metric_supports_kdtree(metric : Metric) -> Bool {
  match metric {
    Euclidean | SquaredEuclidean | Manhattan | Chebyshev | Minkowski(_) => true
    Cosine => false
  }
}

///|
/// A node in a flat array-backed KD-Tree over point index slices `[start, end)`.
priv struct KdNode {
  start : Int32
  end : Int32
  left : Int32
  right : Int32
  bbox_min : Array[Double]
  bbox_max : Array[Double]
}

///|
/// Flat KD-Tree structure holding permuted point indices and bounding-box nodes.
priv struct KdTree {
  dim : Int32
  perm : Array[Int32]
  nodes : Array[KdNode]
}

///|
/// Computes the tight axis-aligned bounding box for points indexed by `perm[start..end)`.
fn compute_bbox(
  points : Array[Array[Double]],
  perm : Array[Int32],
  start : Int32,
  end : Int32,
  dim : Int32,
) -> (Array[Double], Array[Double]) {
  let first = points[perm[start]]
  let bmin = first.copy()
  let bmax = first.copy()
  for i = start + 1; i < end; i = i + 1 {
    let row = points[perm[i]]
    for j = 0; j < dim; j = j + 1 {
      let v = row[j]
      if v < bmin[j] {
        bmin[j] = v
      }
      if v > bmax[j] {
        bmax[j] = v
      }
    }
  }
  (bmin, bmax)
}

///|
/// 3-way quickselect partitioning `perm[lo..hi)` around `target` along coordinate `axis`.
/// Handles repeated coordinates cleanly without quadratic worst-case partitioning.
fn nth_element_axis(
  points : Array[Array[Double]],
  perm : Array[Int32],
  lo_init : Int32,
  hi_init : Int32,
  target : Int32,
  axis : Int32,
) -> Unit {
  let mut lo = lo_init
  let mut hi = hi_init
  while hi - lo > 1 {
    // Median-of-three pivot selection for determinism and balance.
    let mid = lo + (hi - lo) / 2
    let a = points[perm[lo]][axis]
    let b = points[perm[mid]][axis]
    let c = points[perm[hi - 1]][axis]
    let pivot = if (a <= b && b <= c) || (c <= b && b <= a) {
      b
    } else if (b <= a && a <= c) || (c <= a && a <= b) {
      a
    } else {
      c
    }
    let mut lt = lo
    let mut i = lo
    let mut gt = hi
    while i < gt {
      let v = points[perm[i]][axis]
      if v < pivot {
        let tmp = perm[lt]
        perm[lt] = perm[i]
        perm[i] = tmp
        lt += 1
        i += 1
      } else if v > pivot {
        gt -= 1
        let tmp = perm[i]
        perm[i] = perm[gt]
        perm[gt] = tmp
      } else {
        i += 1
      }
    }
    if target < lt {
      hi = lt
    } else if target >= gt {
      lo = gt
    } else {
      return
    }
  }
}

///|
/// Recursively constructs a KD-Tree node in `nodes` and returns its node index.
fn build_kdtree_node(
  points : Array[Array[Double]],
  perm : Array[Int32],
  nodes : Array[KdNode],
  start : Int32,
  end : Int32,
  dim : Int32,
  leaf_size : Int32,
) -> Int32 {
  let (bmin, bmax) = compute_bbox(points, perm, start, end, dim)
  let count = end - start
  if count <= leaf_size {
    let id = nodes.length()
    nodes.push({
      start,
      end,
      left: -1,
      right: -1,
      bbox_min: bmin,
      bbox_max: bmax,
    })
    return id
  }

  let mut best_axis = 0
  let mut best_spread = bmax[0] - bmin[0]
  for j = 1; j < dim; j = j + 1 {
    let sp = bmax[j] - bmin[j]
    if sp > best_spread {
      best_spread = sp
      best_axis = j
    }
  }
  if best_spread <= 0.0 {
    let id = nodes.length()
    nodes.push({
      start,
      end,
      left: -1,
      right: -1,
      bbox_min: bmin,
      bbox_max: bmax,
    })
    return id
  }

  let mid = start + count / 2
  nth_element_axis(points, perm, start, end, mid, best_axis)

  let id = nodes.length()
  nodes.push({
    start,
    end,
    left: -1,
    right: -1,
    bbox_min: bmin,
    bbox_max: bmax,
  })
  let left_id = build_kdtree_node(
    points, perm, nodes, start, mid, dim, leaf_size,
  )
  let right_id = build_kdtree_node(
    points, perm, nodes, mid, end, dim, leaf_size,
  )
  nodes[id] = {
    start,
    end,
    left: left_id,
    right: right_id,
    bbox_min: bmin,
    bbox_max: bmax,
  }
  id
}

///|
/// Builds a KD-Tree over `points`.
fn build_kdtree(
  points : Array[Array[Double]],
  dim : Int32,
  leaf_size~ : Int32 = 24,
) -> KdTree {
  let n = points.length()
  let perm = Array::makei(n, fn(i) { i })
  let nodes : Array[KdNode] = Array(capacity=2 * (n / leaf_size + 1) + 4)
  if n > 0 {
    let _ = build_kdtree_node(points, perm, nodes, 0, n, dim, leaf_size)
  }
  { dim, perm, nodes, }
}

///|
/// Exact lower bound on distance from a point `pt` to any point in axis-aligned box `node`.
fn point_to_box_dist(
  pt : Array[Double],
  node : KdNode,
  dim : Int32,
  metric : Metric,
) -> Double {
  let bmin = node.bbox_min
  let bmax = node.bbox_max
  match metric {
    Euclidean => {
      let mut sum = 0.0
      let mut has_nonzero = false
      for j = 0; j < dim; j = j + 1 {
        let v = pt[j]
        let gap = if v < bmin[j] {
          bmin[j] - v
        } else if v > bmax[j] {
          v - bmax[j]
        } else {
          0.0
        }
        if gap > 0.0 {
          has_nonzero = true
          sum += gap * gap
        }
      }
      if !has_nonzero {
        0.0
      } else if !sum.is_inf() && sum >= 1.0e-280 {
        sum.sqrt()
      } else {
        let scale = point_to_box_dist(pt, node, dim, Chebyshev)
        if scale == 0.0 || scale.is_inf() {
          scale
        } else {
          let mut ssum = 0.0
          for j = 0; j < dim; j = j + 1 {
            let v = pt[j]
            let gap = if v < bmin[j] {
              bmin[j] - v
            } else if v > bmax[j] {
              v - bmax[j]
            } else {
              0.0
            }
            if gap > 0.0 {
              let r = gap / scale
              ssum += r * r
            }
          }
          scale * ssum.sqrt()
        }
      }
    }
    SquaredEuclidean => {
      let mut sum = 0.0
      for j = 0; j < dim; j = j + 1 {
        let v = pt[j]
        let gap = if v < bmin[j] {
          bmin[j] - v
        } else if v > bmax[j] {
          v - bmax[j]
        } else {
          0.0
        }
        sum += gap * gap
      }
      sum
    }
    Manhattan => {
      let mut sum = 0.0
      for j = 0; j < dim; j = j + 1 {
        let v = pt[j]
        let gap = if v < bmin[j] {
          bmin[j] - v
        } else if v > bmax[j] {
          v - bmax[j]
        } else {
          0.0
        }
        sum += gap
      }
      sum
    }
    Chebyshev => {
      let mut best = 0.0
      for j = 0; j < dim; j = j + 1 {
        let v = pt[j]
        let gap = if v < bmin[j] {
          bmin[j] - v
        } else if v > bmax[j] {
          v - bmax[j]
        } else {
          0.0
        }
        if gap > best {
          best = gap
        }
      }
      best
    }
    Minkowski(p) =>
      if p == 1.0 {
        point_to_box_dist(pt, node, dim, Manhattan)
      } else if p == 2.0 {
        point_to_box_dist(pt, node, dim, Euclidean)
      } else {
        let mut sum = 0.0
        let mut has_nonzero = false
        for j = 0; j < dim; j = j + 1 {
          let v = pt[j]
          let gap = if v < bmin[j] {
            bmin[j] - v
          } else if v > bmax[j] {
            v - bmax[j]
          } else {
            0.0
          }
          if gap > 0.0 {
            has_nonzero = true
            sum += @math.pow(gap, p)
          }
        }
        if !has_nonzero {
          0.0
        } else if !sum.is_inf() && sum >= 1.0e-280 {
          @math.pow(sum, 1.0 / p)
        } else {
          let scale = point_to_box_dist(pt, node, dim, Chebyshev)
          if scale == 0.0 || scale.is_inf() {
            scale
          } else {
            let mut ssum = 0.0
            for j = 0; j < dim; j = j + 1 {
              let v = pt[j]
              let gap = if v < bmin[j] {
                bmin[j] - v
              } else if v > bmax[j] {
                v - bmax[j]
              } else {
                0.0
              }
              if gap > 0.0 {
                ssum += @math.pow(gap / scale, p)
              }
            }
            scale * @math.pow(ssum, 1.0 / p)
          }
        }
      }
    Cosine => 0.0
  }
}

///|
/// Exact lower bound on distance between any point in box `a` and any point in box `b`.
fn box_to_box_dist(
  a : KdNode,
  b : KdNode,
  dim : Int32,
  metric : Metric,
) -> Double {
  let amin = a.bbox_min
  let amax = a.bbox_max
  let bmin = b.bbox_min
  let bmax = b.bbox_max
  match metric {
    Euclidean => {
      let mut sum = 0.0
      let mut has_nonzero = false
      for j = 0; j < dim; j = j + 1 {
        let gap = if amax[j] < bmin[j] {
          bmin[j] - amax[j]
        } else if bmax[j] < amin[j] {
          amin[j] - bmax[j]
        } else {
          0.0
        }
        if gap > 0.0 {
          has_nonzero = true
          sum += gap * gap
        }
      }
      if !has_nonzero {
        0.0
      } else if !sum.is_inf() && sum >= 1.0e-280 {
        sum.sqrt()
      } else {
        let scale = box_to_box_dist(a, b, dim, Chebyshev)
        if scale == 0.0 || scale.is_inf() {
          scale
        } else {
          let mut ssum = 0.0
          for j = 0; j < dim; j = j + 1 {
            let gap = if amax[j] < bmin[j] {
              bmin[j] - amax[j]
            } else if bmax[j] < amin[j] {
              amin[j] - bmax[j]
            } else {
              0.0
            }
            if gap > 0.0 {
              let r = gap / scale
              ssum += r * r
            }
          }
          scale * ssum.sqrt()
        }
      }
    }
    SquaredEuclidean => {
      let mut sum = 0.0
      for j = 0; j < dim; j = j + 1 {
        let gap = if amax[j] < bmin[j] {
          bmin[j] - amax[j]
        } else if bmax[j] < amin[j] {
          amin[j] - bmax[j]
        } else {
          0.0
        }
        sum += gap * gap
      }
      sum
    }
    Manhattan => {
      let mut sum = 0.0
      for j = 0; j < dim; j = j + 1 {
        let gap = if amax[j] < bmin[j] {
          bmin[j] - amax[j]
        } else if bmax[j] < amin[j] {
          amin[j] - bmax[j]
        } else {
          0.0
        }
        sum += gap
      }
      sum
    }
    Chebyshev => {
      let mut best = 0.0
      for j = 0; j < dim; j = j + 1 {
        let gap = if amax[j] < bmin[j] {
          bmin[j] - amax[j]
        } else if bmax[j] < amin[j] {
          amin[j] - bmax[j]
        } else {
          0.0
        }
        if gap > best {
          best = gap
        }
      }
      best
    }
    Minkowski(p) =>
      if p == 1.0 {
        box_to_box_dist(a, b, dim, Manhattan)
      } else if p == 2.0 {
        box_to_box_dist(a, b, dim, Euclidean)
      } else {
        let mut sum = 0.0
        let mut has_nonzero = false
        for j = 0; j < dim; j = j + 1 {
          let gap = if amax[j] < bmin[j] {
            bmin[j] - amax[j]
          } else if bmax[j] < amin[j] {
            amin[j] - bmax[j]
          } else {
            0.0
          }
          if gap > 0.0 {
            has_nonzero = true
            sum += @math.pow(gap, p)
          }
        }
        if !has_nonzero {
          0.0
        } else if !sum.is_inf() && sum >= 1.0e-280 {
          @math.pow(sum, 1.0 / p)
        } else {
          let scale = box_to_box_dist(a, b, dim, Chebyshev)
          if scale == 0.0 || scale.is_inf() {
            scale
          } else {
            let mut ssum = 0.0
            for j = 0; j < dim; j = j + 1 {
              let gap = if amax[j] < bmin[j] {
                bmin[j] - amax[j]
              } else if bmax[j] < amin[j] {
                amin[j] - bmax[j]
              } else {
                0.0
              }
              if gap > 0.0 {
                ssum += @math.pow(gap / scale, p)
              }
            }
            scale * @math.pow(ssum, 1.0 / p)
          }
        }
      }
    Cosine => 0.0
  }
}

///|
/// Mutable state passed through KD-Tree k-NN core-distance search.
priv struct KnnState {
  mut count : Int32
  mut evals : Int64
}

///|
/// Branch-and-bound KD-Tree search finding the exact k-th nearest neighbor distance for `q_idx`.
fn kdtree_knn_search(
  tree : KdTree,
  points : Array[Array[Double]],
  q_idx : Int32,
  q_pt : Array[Double],
  k : Int32,
  metric : Metric,
  node_id : Int32,
  heap : Array[Double],
  st : KnnState,
) -> Unit {
  let node = tree.nodes[node_id]
  if node.left < 0 {
    for pos = node.start; pos < node.end; pos = pos + 1 {
      let pid = tree.perm[pos]
      if pid == q_idx {
        continue
      }
      let d = raw_distance(q_pt, points[pid], metric)
      st.evals += 1L
      st.count = bounded_k_push(heap, st.count, k, d)
    }
    return
  }

  let d_left = point_to_box_dist(q_pt, tree.nodes[node.left], tree.dim, metric)
  let d_right = point_to_box_dist(
    q_pt,
    tree.nodes[node.right],
    tree.dim,
    metric,
  )
  let (first_id, first_d, second_id, second_d) = if d_left <= d_right {
    (node.left, d_left, node.right, d_right)
  } else {
    (node.right, d_right, node.left, d_left)
  }

  if st.count < k || first_d < heap[0] {
    kdtree_knn_search(tree, points, q_idx, q_pt, k, metric, first_id, heap, st)
  }
  if st.count < k || second_d < heap[0] {
    kdtree_knn_search(tree, points, q_idx, q_pt, k, metric, second_id, heap, st)
  }
}

///|
/// Computes exact k-th nearest neighbor core distances (including self at 0.0) using the KD-Tree.
fn compute_core_distances_kdtree(
  tree : KdTree,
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
  let mut total_evals = 0L
  for q = 0; q < n; q = q + 1 {
    let st : KnnState = { count: 0, evals: 0L, }
    st.count = bounded_k_push(heap, st.count, k, 0.0)
    kdtree_knn_search(tree, points, q, points[q], k, metric, 0, heap, st)
    core[q] = heap[0]
    total_evals += st.evals
  }
  (core, total_evals)
}

///|
/// Mutable state for Dual-Tree Boruvka MST rounds.
priv struct BoruvkaState {
  tree : KdTree
  points : Array[Array[Double]]
  core : Array[Double]
  metric : Metric
  inv_alpha : Double
  comp_parent : Array[Int32]
  node_core_min : Array[Double]
  node_comp : Array[Int32]
  node_bound : Array[Double]
  comp_best_w : Array[Double]
  comp_best_u : Array[Int32]
  comp_best_v : Array[Int32]
  mut evals : Int64
}

///|
/// Precomputes the minimum core distance inside every KD-Tree node bottom-up.
fn precompute_node_core_min(
  tree : KdTree,
  core : Array[Double],
) -> Array[Double] {
  let num_nodes = tree.nodes.length()
  let out = Array::make(num_nodes, 1.0 / 0.0)
  for nid = num_nodes - 1; nid >= 0; nid = nid - 1 {
    let node = tree.nodes[nid]
    if node.left < 0 {
      let mut best = 1.0 / 0.0
      for pos = node.start; pos < node.end; pos = pos + 1 {
        let c = core[tree.perm[pos]]
        if c < best {
          best = c
        }
      }
      out[nid] = best
    } else {
      let a = out[node.left]
      let b = out[node.right]
      out[nid] = if a <= b { a } else { b }
    }
  }
  out
}

///|
/// Updates `node_comp[nid]` bottom-up: component ID if all points in `nid` share one component, else `-1`.
fn refresh_node_components(st : BoruvkaState) -> Unit {
  let num_nodes = st.tree.nodes.length()
  for nid = num_nodes - 1; nid >= 0; nid = nid - 1 {
    let node = st.tree.nodes[nid]
    if node.left < 0 {
      let first_c = uf_find(st.comp_parent, st.tree.perm[node.start])
      let mut same = true
      for pos = node.start + 1; pos < node.end; pos = pos + 1 {
        if uf_find(st.comp_parent, st.tree.perm[pos]) != first_c {
          same = false
          break
        }
      }
      st.node_comp[nid] = if same { first_c } else { -1 }
    } else {
      let cl = st.node_comp[node.left]
      let cr = st.node_comp[node.right]
      st.node_comp[nid] = if cl >= 0 && cl == cr { cl } else { -1 }
    }
  }
}

///|
/// Attempts to improve component `comp_id`'s best outgoing edge with `(p, r, w)`.
fn try_update_component_edge(
  st : BoruvkaState,
  comp_id : Int32,
  p : Int32,
  r : Int32,
  w : Double,
) -> Unit {
  let cur_w = st.comp_best_w[comp_id]
  let u = if p <= r { p } else { r }
  let v = if p <= r { r } else { p }
  if w < cur_w ||
    (
      w == cur_w &&
      (
        st.comp_best_u[comp_id] < 0 ||
        u < st.comp_best_u[comp_id] ||
        (u == st.comp_best_u[comp_id] && v < st.comp_best_v[comp_id])
      )
    ) {
    st.comp_best_w[comp_id] = w
    st.comp_best_u[comp_id] = u
    st.comp_best_v[comp_id] = v
  }
}

///|
/// Recursive Dual-Tree Boruvka traversal finding minimum outgoing mutual-reachability edges.
fn boruvka_dual_tree(st : BoruvkaState, q_id : Int32, r_id : Int32) -> Unit {
  // Prune 1: all points in q_node and r_node already share one MST component.
  let qc = st.node_comp[q_id]
  if qc >= 0 && qc == st.node_comp[r_id] {
    return
  }

  // Prune 2: mutual reachability lower bound exceeds worst current component bound in q_node.
  let q_bound = st.node_bound[q_id]
  if !q_bound.is_inf() {
    let cmin_q = st.node_core_min[q_id]
    let cmin_r = st.node_core_min[r_id]
    if cmin_q > q_bound || cmin_r > q_bound {
      return
    }
    let bdist = box_to_box_dist(
        st.tree.nodes[q_id],
        st.tree.nodes[r_id],
        st.tree.dim,
        st.metric,
      ) *
      st.inv_alpha
    if bdist > q_bound {
      return
    }
  }

  let q_node = st.tree.nodes[q_id]
  let r_node = st.tree.nodes[r_id]
  let q_leaf = q_node.left < 0
  let r_leaf = r_node.left < 0

  if q_leaf && r_leaf {
    let r_comp = st.node_comp[r_id]
    let r_cmin = st.node_core_min[r_id]
    let mut new_q_bound = 0.0
    for qi = q_node.start; qi < q_node.end; qi = qi + 1 {
      let p = st.tree.perm[qi]
      let cp = uf_find(st.comp_parent, p)
      let cp_core = st.core[p]
      let cur_best_0 = st.comp_best_w[cp]
      if (r_comp < 0 || r_comp != cp) &&
        cp_core <= cur_best_0 &&
        r_cmin <= cur_best_0 {
        let pp = st.points[p]
        let p_r_lb = if cur_best_0.is_inf() {
          0.0
        } else {
          point_to_box_dist(pp, r_node, st.tree.dim, st.metric) * st.inv_alpha
        }
        if p_r_lb <= cur_best_0 {
          for ri = r_node.start; ri < r_node.end; ri = ri + 1 {
            let r = st.tree.perm[ri]
            let cr = uf_find(st.comp_parent, r)
            if cp == cr {
              continue
            }
            let cur_best = st.comp_best_w[cp]
            if cp_core > cur_best {
              break
            }
            let cr_core = st.core[r]
            if cr_core > cur_best {
              continue
            }
            let d = raw_distance(pp, st.points[r], st.metric)
            st.evals += 1L
            let mr = mutual_reachability(cp_core, cr_core, d, st.inv_alpha)
            if mr <= cur_best {
              try_update_component_edge(st, cp, p, r, mr)
            }
          }
        }
      }
      let updated_w = st.comp_best_w[cp]
      if updated_w > new_q_bound {
        new_q_bound = updated_w
      }
    }
    if new_q_bound < st.node_bound[q_id] {
      st.node_bound[q_id] = new_q_bound
    }
    return
  }

  let q_size = q_node.end - q_node.start
  let r_size = r_node.end - r_node.start

  if q_leaf || (!r_leaf && r_size > q_size) {
    let rl = r_node.left
    let rr = r_node.right
    let dl = box_to_box_dist(q_node, st.tree.nodes[rl], st.tree.dim, st.metric)
    let dr = box_to_box_dist(q_node, st.tree.nodes[rr], st.tree.dim, st.metric)
    if dl <= dr {
      boruvka_dual_tree(st, q_id, rl)
      boruvka_dual_tree(st, q_id, rr)
    } else {
      boruvka_dual_tree(st, q_id, rr)
      boruvka_dual_tree(st, q_id, rl)
    }
  } else {
    let ql = q_node.left
    let qr = q_node.right
    boruvka_dual_tree(st, ql, r_id)
    boruvka_dual_tree(st, qr, r_id)
    let bl = st.node_bound[ql]
    let br = st.node_bound[qr]
    let merged = if bl >= br { bl } else { br }
    if merged < st.node_bound[q_id] {
      st.node_bound[q_id] = merged
    }
  }
}

///|
/// Computes per-node minimum core distance restricted to clustered points (`labels[p] >= 0`).
/// Nodes containing no clustered points are marked with `-1.0` so prediction search prunes
/// pure-noise subtrees in O(1).
fn precompute_clustered_node_core_min(
  tree : KdTree,
  core : Array[Double],
  labels : Array[Int32],
) -> Array[Double] {
  let m = tree.nodes.length()
  let out = Array::make(m, -1.0)
  for id = m - 1; id >= 0; id = id - 1 {
    let node = tree.nodes[id]
    if node.left < 0 {
      let mut best = -1.0
      for pos = node.start; pos < node.end; pos = pos + 1 {
        let pid = tree.perm[pos]
        if labels[pid] >= 0 {
          let c = core[pid]
          if best < 0.0 || c < best {
            best = c
          }
        }
      }
      out[id] = best
    } else {
      let bl = out[node.left]
      let br = out[node.right]
      out[id] = if bl < 0.0 {
        br
      } else if br < 0.0 {
        bl
      } else if bl <= br {
        bl
      } else {
        br
      }
    }
  }
  out
}

///|
/// Builds exact core distances and mutual reachability MST using KD-Tree + Dual-Tree Boruvka.
/// Also returns the constructed KD-Tree so `ClusterModel` can reuse it for exact branch-and-bound
/// out-of-sample prediction at zero extra build cost.
fn build_core_and_mst_kdtree_boruvka(
  points : Array[Array[Double]],
  dim : Int32,
  k : Int32,
  metric : Metric,
  alpha : Double,
) -> (Array[Double], Array[MstEdge], Int64, KdTree?) {
  let n = points.length()
  if n == 0 {
    return ([], [], 0L, None)
  }
  if n == 1 {
    return ([0.0], [], 0L, None)
  }

  let tree = build_kdtree(points, dim, leaf_size=24)
  let (core, core_evals) = compute_core_distances_kdtree(
    tree, points, k, metric,
  )

  let num_nodes = tree.nodes.length()
  let inf = 1.0 / 0.0
  let st : BoruvkaState = {
    tree,
    points,
    core,
    metric,
    inv_alpha: 1.0 / alpha,
    comp_parent: Array::makei(n, fn(i) { i }),
    node_core_min: precompute_node_core_min(tree, core),
    node_comp: Array::make(num_nodes, -1),
    node_bound: Array::make(num_nodes, inf),
    comp_best_w: Array::make(n, inf),
    comp_best_u: Array::make(n, -1),
    comp_best_v: Array::make(n, -1),
    evals: core_evals,
  }

  let mst_edges : Array[MstEdge] = Array(capacity=n - 1)
  let mut num_components = n

  while num_components > 1 {
    refresh_node_components(st)
    for i = 0; i < num_nodes; i = i + 1 {
      st.node_bound[i] = inf
    }
    for i = 0; i < n; i = i + 1 {
      st.comp_best_w[i] = inf
      st.comp_best_u[i] = -1
      st.comp_best_v[i] = -1
    }

    boruvka_dual_tree(st, 0, 0)

    let round_edges : Array[MstEdge] = []
    for i = 0; i < n; i = i + 1 {
      if st.comp_parent[i] == i && st.comp_best_u[i] >= 0 {
        round_edges.push({
          u: st.comp_best_u[i],
          v: st.comp_best_v[i],
          weight: st.comp_best_w[i],
        })
      }
    }
    round_edges.sort_by(compare_mst_edges)

    let mut merged_any = false
    for e in round_edges {
      let ru = uf_find(st.comp_parent, e.u)
      let rv = uf_find(st.comp_parent, e.v)
      if ru != rv {
        if ru < rv {
          st.comp_parent[rv] = ru
        } else {
          st.comp_parent[ru] = rv
        }
        mst_edges.push(e)
        num_components -= 1
        merged_any = true
        if num_components == 1 {
          break
        }
      }
    }
    if !merged_any {
      break
    }
  }

  (core, mst_edges, st.evals, Some(tree))
}
