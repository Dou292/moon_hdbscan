///|
/// Validates a dense N x D feature matrix against finiteness, rectangular shape, and resource budget.
fn validate_feature_matrix(
  points : Array[Array[Double]],
  cfg : Config,
) -> (Int32, Int32) raise HdbscanError {
  let n = points.length()
  if n == 0 {
    raise EmptyInput("input feature matrix must contain at least one point")
  }
  if n > cfg.budget.max_points {
    raise BudgetExceeded(
      "point count \{n} exceeds max_points budget \{cfg.budget.max_points}",
    )
  }
  let d = points[0].length()
  if d == 0 {
    raise EmptyInput("feature vectors must have at least one dimension")
  }
  if d > cfg.budget.max_dim {
    raise BudgetExceeded(
      "feature dimension \{d} exceeds max_dim budget \{cfg.budget.max_dim}",
    )
  }
  for i = 0; i < n; i = i + 1 {
    let row = points[i]
    if row.length() != d {
      raise DimensionMismatch(
        "row \{i} has length \{row.length()}, expected \{d}",
      )
    }
    for j = 0; j < d; j = j + 1 {
      let v = row[j]
      if v.is_nan() || v.is_inf() {
        raise NonFiniteValue("non-finite value at point \{i}, feature \{j}")
      }
    }
  }
  let eff_ms = cfg.effective_min_samples()
  if eff_ms > n {
    raise InvalidParameter(
      "min_samples (\{eff_ms}) must not exceed number of points (\{n})",
    )
  }
  // Check pairwise budget before allocating core distance / Prim buffers.
  let n64 = n.to_int64()
  let pairs_needed = n64 * (n64 - 1L) / 2L
  if pairs_needed > cfg.budget.max_distance_evals {
    raise BudgetExceeded(
      "estimated pairwise evaluations (\{pairs_needed}) exceed budget (\{cfg.budget.max_distance_evals})",
    )
  }
  (n, d)
}

///|
/// Validates a symmetric N x N non-negative precomputed distance matrix.
fn validate_distance_matrix(
  matrix : Array[Array[Double]],
  cfg : Config,
) -> Int32 raise HdbscanError {
  let n = matrix.length()
  if n == 0 {
    raise EmptyInput("precomputed distance matrix must be non-empty")
  }
  if n > cfg.budget.max_points {
    raise BudgetExceeded(
      "matrix size \{n} exceeds max_points budget \{cfg.budget.max_points}",
    )
  }
  for i = 0; i < n; i = i + 1 {
    if matrix[i].length() != n {
      raise InvalidDistanceMatrix(
        "row \{i} has length \{matrix[i].length()}, expected square size \{n}",
      )
    }
  }
  for i = 0; i < n; i = i + 1 {
    let diag = matrix[i][i]
    if diag.is_nan() || diag.is_inf() || diag != 0.0 {
      raise InvalidDistanceMatrix(
        "diagonal entry (\{i}, \{i}) must be 0.0, got \{diag}",
      )
    }
    for j = i + 1; j < n; j = j + 1 {
      let a = matrix[i][j]
      let b = matrix[j][i]
      if a.is_nan() || a.is_inf() || b.is_nan() || b.is_inf() {
        raise NonFiniteValue(
          "non-finite distance at (\{i}, \{j}) or (\{j}, \{i})",
        )
      }
      if a < 0.0 || b < 0.0 {
        raise InvalidDistanceMatrix("negative distance at (\{i}, \{j})")
      }
      let scale = 1.0 + a.abs() + b.abs()
      if (a - b).abs() > 1.0e-12 * scale {
        raise InvalidDistanceMatrix(
          "distance matrix is asymmetric at (\{i}, \{j}): \{a} vs \{b}",
        )
      }
    }
  }
  let eff_ms = cfg.effective_min_samples()
  if eff_ms > n {
    raise InvalidParameter(
      "min_samples (\{eff_ms}) must not exceed number of points (\{n})",
    )
  }
  let n64 = n.to_int64()
  let pairs_needed = n64 * (n64 - 1L) / 2L
  if pairs_needed > cfg.budget.max_distance_evals {
    raise BudgetExceeded(
      "estimated matrix reads (\{pairs_needed}) exceed budget (\{cfg.budget.max_distance_evals})",
    )
  }
  n
}

///|
/// Computes the pairwise distance between two equal-length feature vectors under `metric`.
pub fn pairwise_distance(
  a : Array[Double],
  b : Array[Double],
  metric : Metric,
) -> Double raise HdbscanError {
  if a.length() != b.length() {
    raise DimensionMismatch(
      "vector length mismatch: \{a.length()} vs \{b.length()}",
    )
  }
  if a.length() == 0 {
    raise EmptyInput("cannot compute distance on empty vectors")
  }
  match metric {
    Minkowski(p) =>
      if p.is_nan() || p.is_inf() || p < 1.0 {
        raise InvalidParameter("Minkowski exponent p must be finite and >= 1.0")
      }
    _ => ()
  }
  for i = 0; i < a.length(); i = i + 1 {
    if a[i].is_nan() || a[i].is_inf() || b[i].is_nan() || b[i].is_inf() {
      raise NonFiniteValue("non-finite coordinate at index \{i}")
    }
  }
  raw_distance(a, b, metric)
}

///|
/// Computes overflow/underflow-safe Euclidean distance between validated equal-length vectors.
/// Uses a fast unscaled single pass for normal magnitudes and rescales by max |diff| only near
/// IEEE-754 overflow or underflow boundaries.
fn euclidean_distance(a : Array[Double], b : Array[Double]) -> Double {
  let d = a.length()
  let mut sum = 0.0
  let mut has_nonzero = false
  for i = 0; i < d; i = i + 1 {
    let diff = (a[i] - b[i]).abs()
    if diff > 0.0 {
      has_nonzero = true
      sum += diff * diff
    }
  }
  if !has_nonzero {
    return 0.0
  }
  if !sum.is_inf() && sum >= 1.0e-280 {
    return sum.sqrt()
  }
  let mut scale = 0.0
  for i = 0; i < d; i = i + 1 {
    let diff = (a[i] - b[i]).abs()
    if diff > scale {
      scale = diff
    }
  }
  if scale == 0.0 || scale.is_inf() {
    return scale
  }
  let mut scaled_sum = 0.0
  for i = 0; i < d; i = i + 1 {
    let r = (a[i] - b[i]).abs() / scale
    scaled_sum += r * r
  }
  scale * scaled_sum.sqrt()
}

///|
/// Computes overflow/underflow-safe Minkowski(p) distance (p >= 1) between validated equal-length vectors.
fn minkowski_distance(
  a : Array[Double],
  b : Array[Double],
  p : Double,
) -> Double {
  let d = a.length()
  let mut sum = 0.0
  let mut has_nonzero = false
  for i = 0; i < d; i = i + 1 {
    let diff = (a[i] - b[i]).abs()
    if diff > 0.0 {
      has_nonzero = true
      sum += @math.pow(diff, p)
    }
  }
  if !has_nonzero {
    return 0.0
  }
  if !sum.is_inf() && sum >= 1.0e-280 {
    return @math.pow(sum, 1.0 / p)
  }
  let mut scale = 0.0
  for i = 0; i < d; i = i + 1 {
    let diff = (a[i] - b[i]).abs()
    if diff > scale {
      scale = diff
    }
  }
  if scale == 0.0 || scale.is_inf() {
    return scale
  }
  let mut scaled_sum = 0.0
  for i = 0; i < d; i = i + 1 {
    let diff = (a[i] - b[i]).abs()
    if diff > 0.0 {
      scaled_sum += @math.pow(diff / scale, p)
    }
  }
  scale * @math.pow(scaled_sum, 1.0 / p)
}

///|
/// Computes overflow/underflow-safe Cosine distance clamped to `[0.0, 2.0]`.
fn cosine_distance(a : Array[Double], b : Array[Double]) -> Double {
  let d = a.length()
  let mut dot = 0.0
  let mut na = 0.0
  let mut nb = 0.0
  let mut a_nz = false
  let mut b_nz = false
  for i = 0; i < d; i = i + 1 {
    let ai = a[i]
    let bi = b[i]
    if ai != 0.0 {
      a_nz = true
    }
    if bi != 0.0 {
      b_nz = true
    }
    dot += ai * bi
    na += ai * ai
    nb += bi * bi
  }
  if !a_nz && !b_nz {
    return 0.0
  }
  if !a_nz || !b_nz {
    return 1.0
  }
  if !na.is_inf() &&
    !nb.is_inf() &&
    !dot.is_inf() &&
    !dot.is_nan() &&
    na >= 1.0e-280 &&
    nb >= 1.0e-280 {
    let dn = na.sqrt() * nb.sqrt()
    if !dn.is_inf() && dn > 0.0 {
      let dist = 1.0 - dot / dn
      return if dist < 0.0 { 0.0 } else if dist > 2.0 { 2.0 } else { dist }
    }
  }
  // Rescale each vector by its L-infinity norm so dot / (||a|| * ||b||) cannot overflow or underflow.
  let mut sa = 0.0
  let mut sb = 0.0
  for i = 0; i < d; i = i + 1 {
    let aa = a[i].abs()
    let bb = b[i].abs()
    if aa > sa {
      sa = aa
    }
    if bb > sb {
      sb = bb
    }
  }
  let mut sdot = 0.0
  let mut sna = 0.0
  let mut snb = 0.0
  for i = 0; i < d; i = i + 1 {
    let ai = a[i] / sa
    let bi = b[i] / sb
    sdot += ai * bi
    sna += ai * ai
    snb += bi * bi
  }
  let sdenom = sna.sqrt() * snb.sqrt()
  if sdenom <= 0.0 {
    return 1.0
  }
  let dist = 1.0 - sdot / sdenom
  if dist < 0.0 {
    0.0
  } else if dist > 2.0 {
    2.0
  } else {
    dist
  }
}

///|
/// Fast unchecked pairwise distance kernel for already-validated equal-length vectors.
fn raw_distance(
  a : Array[Double],
  b : Array[Double],
  metric : Metric,
) -> Double {
  let d = a.length()
  match metric {
    Euclidean => euclidean_distance(a, b)
    SquaredEuclidean => {
      let mut sum = 0.0
      for i = 0; i < d; i = i + 1 {
        let diff = a[i] - b[i]
        sum += diff * diff
      }
      sum
    }
    Manhattan => {
      let mut sum = 0.0
      for i = 0; i < d; i = i + 1 {
        sum += (a[i] - b[i]).abs()
      }
      sum
    }
    Chebyshev => {
      let mut best = 0.0
      for i = 0; i < d; i = i + 1 {
        let diff = (a[i] - b[i]).abs()
        if diff > best {
          best = diff
        }
      }
      best
    }
    Cosine => cosine_distance(a, b)
    Minkowski(p) =>
      if p == 1.0 {
        let mut sum = 0.0
        for i = 0; i < d; i = i + 1 {
          sum += (a[i] - b[i]).abs()
        }
        sum
      } else if p == 2.0 {
        euclidean_distance(a, b)
      } else {
        minkowski_distance(a, b, p)
      }
  }
}

///|
/// Deep-copies validated feature vectors so subsequent caller mutations cannot affect a fitted model.
fn clone_feature_matrix(points : Array[Array[Double]]) -> Array[Array[Double]] {
  let out : Array[Array[Double]] = Array(capacity=points.length())
  for row in points {
    out.push(row.copy())
  }
  out
}
