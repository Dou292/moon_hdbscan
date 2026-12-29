///|
/// Validates a single unseen query feature vector against a fitted `ClusterModel`.
fn validate_query_point(
  model : ClusterModel,
  point : Array[Double],
) -> Unit raise HdbscanError {
  if model.precomputed {
    raise ModelMismatch(
      "approximate prediction requires a model fitted on feature vectors, not a precomputed distance matrix",
    )
  }
  if point.length() != model.n_features {
    raise DimensionMismatch(
      "query point has dimension \{point.length()}, expected \{model.n_features}",
    )
  }
  for j = 0; j < point.length(); j = j + 1 {
    let v = point[j]
    if v.is_nan() || v.is_inf() {
      raise NonFiniteValue("non-finite coordinate at query feature \{j}")
    }
  }
}

///|
/// Mutable best-attachment accumulator for exact KD-Tree branch-and-bound prediction.
priv struct PredictSearchState {
  mut best_pt : Int32
  mut best_attach : Double
  mut best_raw : Double
}

///|
/// Exact branch-and-bound KD-Tree search finding the clustered training point minimizing
/// `(mutual_reachability_attach, raw_distance, point_index)` — mathematically identical
/// to scanning all clustered points linearly.
fn kdtree_predict_search(
  model : ClusterModel,
  tree : KdTree,
  point : Array[Double],
  inv_alpha : Double,
  node_id : Int32,
  st : PredictSearchState,
) -> Unit {
  let cmin = model.pred_node_core_min[node_id]
  if cmin < 0.0 || cmin > st.best_attach {
    return
  }
  let node = tree.nodes[node_id]
  if node.left < 0 {
    for pos = node.start; pos < node.end; pos = pos + 1 {
      let i = tree.perm[pos]
      if model.labels[i] < 0 {
        continue
      }
      let ci = model.core_distances[i]
      if ci > st.best_attach {
        continue
      }
      let d = raw_distance(point, model.training_points[i], model.config.metric)
      let scaled = d * inv_alpha
      let att = if ci >= scaled { ci } else { scaled }
      if st.best_pt == -1 ||
        att < st.best_attach ||
        (
          att == st.best_attach &&
          (d < st.best_raw || (d == st.best_raw && i < st.best_pt))
        ) {
        st.best_pt = i
        st.best_attach = att
        st.best_raw = d
      }
    }
    return
  }

  let left_id = node.left
  let right_id = node.right
  let cl = model.pred_node_core_min[left_id]
  let cr = model.pred_node_core_min[right_id]
  let inf = 1.0 / 0.0
  let dl = if cl < 0.0 {
    inf
  } else {
    point_to_box_dist(point, tree.nodes[left_id], tree.dim, model.config.metric) *
    inv_alpha
  }
  let dr = if cr < 0.0 {
    inf
  } else {
    point_to_box_dist(
      point,
      tree.nodes[right_id],
      tree.dim,
      model.config.metric,
    ) *
    inv_alpha
  }
  let lb_l = if cl < 0.0 { inf } else if cl >= dl { cl } else { dl }
  let lb_r = if cr < 0.0 { inf } else if cr >= dr { cr } else { dr }

  if lb_l <= lb_r {
    if cl >= 0.0 && lb_l <= st.best_attach {
      kdtree_predict_search(model, tree, point, inv_alpha, left_id, st)
    }
    if cr >= 0.0 && lb_r <= st.best_attach {
      kdtree_predict_search(model, tree, point, inv_alpha, right_id, st)
    }
  } else {
    if cr >= 0.0 && lb_r <= st.best_attach {
      kdtree_predict_search(model, tree, point, inv_alpha, right_id, st)
    }
    if cl >= 0.0 && lb_l <= st.best_attach {
      kdtree_predict_search(model, tree, point, inv_alpha, left_id, st)
    }
  }
}

///|
/// Predicts cluster assignment and membership strength for a single unseen query point
/// using the fitted model's core distances and condensed cluster tree without modifying the model.
pub fn ClusterModel::predict_point(
  self : ClusterModel,
  point : Array[Double],
) -> Prediction raise HdbscanError {
  validate_query_point(self, point)

  let n = self.n_points
  let inv_alpha = 1.0 / self.config.alpha
  let inf = 1.0 / 0.0

  if self.n_clusters == 0 {
    // Still report exact nearest mutual-reachability distance for diagnostic transparency.
    let mut best_d = inf
    for i = 0; i < n; i = i + 1 {
      let d = raw_distance(point, self.training_points[i], self.config.metric)
      let att = if self.core_distances[i] >= d * inv_alpha {
        self.core_distances[i]
      } else {
        d * inv_alpha
      }
      if att < best_d {
        best_d = att
      }
    }
    return { label: -1, probability: 0.0, attach_distance: best_d, }
  }

  // Find the clustered training point giving the tightest mutual-reachability attachment.
  let (best_pt, best_attach) = match self.pred_tree {
    Some(tree) => {
      let st : PredictSearchState = {
        best_pt: -1,
        best_attach: inf,
        best_raw: inf,
      }
      kdtree_predict_search(self, tree, point, inv_alpha, 0, st)
      (st.best_pt, st.best_attach)
    }
    None => {
      let mut bp = -1
      let mut ba = inf
      let mut br = inf
      for i = 0; i < n; i = i + 1 {
        if self.labels[i] < 0 {
          continue
        }
        let ci = self.core_distances[i]
        if ci > ba {
          continue
        }
        let d = raw_distance(point, self.training_points[i], self.config.metric)
        let scaled = d * inv_alpha
        let att = if ci >= scaled { ci } else { scaled }
        if bp == -1 ||
          att < ba ||
          (att == ba && (d < br || (d == br && i < bp))) {
          bp = i
          ba = att
          br = d
        }
      }
      (bp, ba)
    }
  }

  if best_pt < 0 {
    return { label: -1, probability: 0.0, attach_distance: inf, }
  }

  let lbl = self.labels[best_pt]
  let lam_q = distance_to_lambda(best_attach)
  let threshold = self.selected_birth_lambdas[lbl]
  let max_l = self.selected_max_lambdas[lbl]

  if lam_q < threshold {
    return { label: -1, probability: 0.0, attach_distance: best_attach, }
  }

  let prob = if max_l == 0.0 || lam_q.is_inf() {
    1.0
  } else if max_l.is_inf() {
    if lam_q >= max_l {
      1.0
    } else {
      0.0
    }
  } else {
    let ratio = lam_q / max_l
    if ratio > 1.0 {
      1.0
    } else if ratio < 0.0 {
      0.0
    } else {
      ratio
    }
  }

  { label: lbl, probability: prob, attach_distance: best_attach, }
}

///|
/// Predicts cluster assignments for a batch of unseen query points without modifying the model.
/// Validates all points before running prediction so errors remain atomic.
pub fn ClusterModel::predict_batch(
  self : ClusterModel,
  points : Array[Array[Double]],
) -> Array[Prediction] raise HdbscanError {
  if self.precomputed {
    raise ModelMismatch(
      "approximate prediction requires a model fitted on feature vectors, not a precomputed distance matrix",
    )
  }
  for i = 0; i < points.length(); i = i + 1 {
    validate_query_point(self, points[i])
  }
  let out : Array[Prediction] = Array(capacity=points.length())
  for pt in points {
    out.push(self.predict_point(pt))
  }
  out
}
