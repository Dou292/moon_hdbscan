///|
/// Validates a dense N x D feature matrix against finiteness, rectangular shape, and resource budget.
fn validate_feature_matrix(
  points : Array[Array[Double]],
  cfg : Config,
) -> (Int, Int) raise HdbscanError {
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
) -> Int raise HdbscanError {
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
/// Fast unchecked pairwise distance kernel for already-validated equal-length vectors.
fn raw_distance(
  a : Array[Double],
  b : Array[Double],
  metric : Metric,
) -> Double {
  let d = a.length()
  match metric {
    Euclidean => {
      let mut sum = 0.0
      for i = 0; i < d; i = i + 1 {
        let diff = a[i] - b[i]
        sum += diff * diff
      }
      sum.sqrt()
    }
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
    Cosine => {
      let mut dot = 0.0
      let mut na = 0.0
      let mut nb = 0.0
      for i = 0; i < d; i = i + 1 {
        let ai = a[i]
        let bi = b[i]
        dot += ai * bi
        na += ai * ai
        nb += bi * bi
      }
      if na == 0.0 && nb == 0.0 {
        0.0
      } else if na == 0.0 || nb == 0.0 {
        1.0
      } else {
        let denom = (na * nb).sqrt()
        let dist = 1.0 - dot / denom
        if dist < 0.0 {
          0.0
        } else if dist > 2.0 {
          2.0
        } else {
          dist
        }
      }
    }
    Minkowski(p) =>
      if p == 1.0 {
        let mut sum = 0.0
        for i = 0; i < d; i = i + 1 {
          sum += (a[i] - b[i]).abs()
        }
        sum
      } else if p == 2.0 {
        let mut sum = 0.0
        for i = 0; i < d; i = i + 1 {
          let diff = a[i] - b[i]
          sum += diff * diff
        }
        sum.sqrt()
      } else {
        let mut sum = 0.0
        for i = 0; i < d; i = i + 1 {
          let diff = (a[i] - b[i]).abs()
          sum += @math.pow(diff, p)
        }
        @math.pow(sum, 1.0 / p)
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
