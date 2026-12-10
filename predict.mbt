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
  let mut best_pt = -1
  let mut best_attach = inf
  let mut best_raw = inf
  for i = 0; i < n; i = i + 1 {
    if self.labels[i] < 0 {
      continue
    }
    let d = raw_distance(point, self.training_points[i], self.config.metric)
    let scaled = d * inv_alpha
    let att = if self.core_distances[i] >= scaled {
      self.core_distances[i]
    } else {
      scaled
    }
    if best_pt == -1 ||
      att < best_attach ||
      (att == best_attach && (d < best_raw || (d == best_raw && i < best_pt))) {
      best_pt = i
      best_attach = att
      best_raw = d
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
