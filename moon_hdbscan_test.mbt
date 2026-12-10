///|
fn approx_eq(a : Double, b : Double, tol : Double) -> Bool {
  (a - b).abs() <= tol
}

///|
test "metrics exact values across all six built-in distances" {
  let a = [1.0, 2.0, -3.0]
  let b = [4.0, -2.0, 9.0]
  // diffs = [3, 4, 12] -> sq = 9 + 16 + 144 = 169 -> l2 = 13, l1 = 19, linf = 12
  assert_true(
    approx_eq(@moon_hdbscan.pairwise_distance(a, b, Euclidean), 13.0, 1.0e-12),
  )
  assert_true(
    approx_eq(
      @moon_hdbscan.pairwise_distance(a, b, SquaredEuclidean),
      169.0,
      1.0e-12,
    ),
  )
  assert_true(
    approx_eq(@moon_hdbscan.pairwise_distance(a, b, Manhattan), 19.0, 1.0e-12),
  )
  assert_true(
    approx_eq(@moon_hdbscan.pairwise_distance(a, b, Chebyshev), 12.0, 1.0e-12),
  )
  assert_true(
    approx_eq(
      @moon_hdbscan.pairwise_distance(a, b, Minkowski(2.0)),
      13.0,
      1.0e-12,
    ),
  )
  let p3 = @moon_hdbscan.pairwise_distance(a, b, Minkowski(3.0))
  // (27 + 64 + 1728)^(1/3) = 1819^(1/3) = 12.207054953820636
  assert_true(approx_eq(p3, 12.207054953820636, 1.0e-11))
  // Cosine on orthogonal vectors = 1.0, parallel vectors = 0.0
  assert_true(
    approx_eq(
      @moon_hdbscan.pairwise_distance([1.0, 0.0], [0.0, 2.0], Cosine),
      1.0,
      1.0e-12,
    ),
  )
  assert_true(
    approx_eq(
      @moon_hdbscan.pairwise_distance([2.0, 4.0], [1.0, 2.0], Cosine),
      0.0,
      1.0e-12,
    ),
  )
}

///|
test "two well-separated clusters plus explicit outlier" {
  let pts : Array[Array[Double]] = [
    [0.0, 0.0],
    [0.1, 0.0],
    [0.0, 0.1],
    [0.1, 0.1],
    [0.05, 0.05],
    [5.0, 5.0],
    [5.1, 5.0],
    [5.0, 5.1],
    [5.1, 5.1],
    [5.05, 5.05],
    [20.0, 20.0],
  ]
  let cfg = @moon_hdbscan.Config::new(min_cluster_size=3, min_samples=Some(3))
  let model = @moon_hdbscan.fit(pts, config=cfg)
  assert_eq(model.n_points(), 11)
  assert_eq(model.n_features(), 2)
  assert_eq(model.n_clusters(), 2)
  assert_eq(model.mst_edges().length(), 10)
  assert_eq(model.single_linkage().length(), 10)
  let labels = model.labels()
  let probs = model.probabilities()
  // Points 0..4 share one cluster, 5..9 share the other, point 10 is noise (-1).
  let c0 = labels[0]
  let c1 = labels[5]
  assert_true(c0 >= 0 && c1 >= 0 && c0 != c1)
  for i = 0; i < 5; i = i + 1 {
    assert_eq(labels[i], c0)
    assert_true(approx_eq(probs[i], 1.0, 1.0e-12))
  }
  for i = 5; i < 10; i = i + 1 {
    assert_eq(labels[i], c1)
    assert_true(approx_eq(probs[i], 1.0, 1.0e-12))
  }
  assert_eq(labels[10], -1)
  assert_true(approx_eq(probs[10], 0.0, 1.0e-12))
  // Centroids and medoids point to the tight cluster centers.
  let centroids = model.centroids()
  let medoids = model.medoids()
  assert_eq(centroids.length(), 2)
  assert_eq(medoids.length(), 2)
  assert_true(approx_eq(centroids[c0][0], 0.05, 1.0e-12))
  assert_true(approx_eq(centroids[c1][0], 5.05, 1.0e-12))
  assert_eq(medoids[c0], 4)
  assert_eq(medoids[c1], 9)
}

///|
test "multi-density clusters recovered without single global eps" {
  // Dense cluster (spacing ~0.05) + sparse cluster (spacing ~0.8) + far noise
  let pts : Array[Array[Double]] = [
    // Cluster A (dense, 6 points around (0, 0))
    [0.00, 0.00],
    [0.05, 0.00],
    [0.00, 0.05],
    [0.05, 0.05],
    [0.025, 0.025],
    [0.025, -0.02],
    // Cluster B (sparse, 6 points around (10, 0))
    [10.0, 0.0],
    [10.8, 0.0],
    [10.0, 0.8],
    [10.8, 0.8],
    [10.4, 0.4],
    [10.4, -0.3],
    // Noise (farther than inter-cluster gap ~10.0)
    [5.0, 15.0],
    [-8.0, 12.0],
  ]
  let cfg = @moon_hdbscan.Config::new(min_cluster_size=4, min_samples=Some(3))
  let model = @moon_hdbscan.fit(pts, config=cfg)
  assert_eq(model.n_clusters(), 2)
  let labels = model.labels()
  let ca = labels[0]
  let cb = labels[6]
  assert_true(ca >= 0 && cb >= 0 && ca != cb)
  for i = 0; i < 6; i = i + 1 {
    assert_eq(labels[i], ca)
  }
  for i = 6; i < 12; i = i + 1 {
    assert_eq(labels[i], cb)
  }
  let probs = model.probabilities()
  assert_eq(labels[12], -1)
  assert_true(approx_eq(probs[12], 0.0, 1.0e-12))
  assert_eq(labels[13], -1)
  assert_true(approx_eq(probs[13], 0.0, 1.0e-12))
}

///|
test "precomputed distance matrix matches feature Euclidean fit" {
  let pts : Array[Array[Double]] = [
    [0.0, 0.0],
    [0.12, 0.02],
    [0.02, 0.14],
    [0.15, 0.11],
    [0.07, 0.06],
    [4.0, 4.0],
    [4.2, 4.0],
    [4.0, 4.3],
    [4.25, 4.25],
    [4.1, 4.15],
    [15.0, -3.0],
  ]
  let n = pts.length()
  let mat : Array[Array[Double]] = Array::makei(n, fn(i) {
    Array::makei(n, fn(j) {
      if i == j {
        0.0
      } else {
        let dx = pts[i][0] - pts[j][0]
        let dy = pts[i][1] - pts[j][1]
        (dx * dx + dy * dy).sqrt()
      }
    })
  })
  let cfg = @moon_hdbscan.Config::new(min_cluster_size=3, min_samples=Some(3))
  let m_feat = @moon_hdbscan.fit(pts, config=cfg)
  let m_prec = @moon_hdbscan.fit_precomputed(mat, config=cfg)
  assert_eq(m_feat.n_clusters(), m_prec.n_clusters())
  assert_eq(m_feat.labels(), m_prec.labels())
  assert_true(
    approx_eq(m_feat.mst_total_weight(), m_prec.mst_total_weight(), 1.0e-12),
  )
  let pf = m_feat.probabilities()
  let pp = m_prec.probabilities()
  for i = 0; i < n; i = i + 1 {
    assert_true(approx_eq(pf[i], pp[i], 1.0e-12))
  }
  assert_true(m_prec.is_precomputed())
  assert_eq(m_prec.medoids(), m_feat.medoids())
}

///|
test "exact duplicate points do not produce NaN in probabilities or persistence" {
  let pts : Array[Array[Double]] = [
    [1.0, 1.0],
    [1.0, 1.0],
    [1.0, 1.0],
    [1.0, 1.0],
    [9.0, 9.0],
    [9.0, 9.0],
    [9.0, 9.0],
    [9.0, 9.0],
    [25.0, 25.0],
  ]
  let cfg = @moon_hdbscan.Config::new(min_cluster_size=3, min_samples=Some(3))
  let model = @moon_hdbscan.fit(pts, config=cfg)
  assert_eq(model.n_clusters(), 2)
  for p in model.probabilities() {
    assert_true(!p.is_nan() && !p.is_inf() && p >= 0.0 && p <= 1.0)
  }
  for pers in model.cluster_persistence() {
    assert_true(!pers.is_nan() && !pers.is_inf())
  }
  assert_eq(model.labels()[8], -1)
}

///|
test "allow_single_cluster toggles root selection when no split occurs" {
  let pts : Array[Array[Double]] = [
    [0.0, 0.0],
    [0.1, 0.0],
    [0.2, 0.0],
    [0.0, 0.1],
    [0.1, 0.1],
    [0.2, 0.1],
  ]
  let cfg_false = @moon_hdbscan.Config::new(
    min_cluster_size=4,
    min_samples=Some(3),
    allow_single_cluster=false,
  )
  let m_false = @moon_hdbscan.fit(pts, config=cfg_false)
  assert_eq(m_false.n_clusters(), 0)
  for l in m_false.labels() {
    assert_eq(l, -1)
  }

  let cfg_true = @moon_hdbscan.Config::new(
    min_cluster_size=4,
    min_samples=Some(3),
    allow_single_cluster=true,
  )
  let m_true = @moon_hdbscan.fit(pts, config=cfg_true)
  assert_eq(m_true.n_clusters(), 1)
  let mut in_c0 = 0
  for l in m_true.labels() {
    if l == 0 {
      in_c0 += 1
    } else {
      assert_eq(l, -1)
    }
  }
  assert_true(in_c0 >= 4)

  let cfg_true_eps = @moon_hdbscan.Config::new(
    min_cluster_size=4,
    min_samples=Some(3),
    allow_single_cluster=true,
    cluster_selection_epsilon=0.5,
  )
  let m_true_eps = @moon_hdbscan.fit(pts, config=cfg_true_eps)
  assert_eq(m_true_eps.n_clusters(), 1)
  for l in m_true_eps.labels() {
    assert_eq(l, 0)
  }
}

///|
test "error contracts reject malformed inputs and budget overflow cleanly" {
  // Empty input
  let mut got_empty = false
  try {
    let _ = @moon_hdbscan.fit([])
  } catch {
    @moon_hdbscan.EmptyInput(_) => got_empty = true
    _ => ()
  }
  assert_true(got_empty)

  // Jagged rows
  let mut got_dim = false
  try {
    let _ = @moon_hdbscan.fit([[1.0, 2.0], [3.0]])
  } catch {
    @moon_hdbscan.DimensionMismatch(_) => got_dim = true
    _ => ()
  }
  assert_true(got_dim)

  // NaN coordinate
  let mut got_nan = false
  try {
    let _ = @moon_hdbscan.fit([[0.0 / 0.0, 1.0], [2.0, 3.0]])
  } catch {
    @moon_hdbscan.NonFiniteValue(_) => got_nan = true
    _ => ()
  }
  assert_true(got_nan)

  // Invalid config
  let mut got_param = false
  try {
    let _ = @moon_hdbscan.Config::new(min_cluster_size=1)
  } catch {
    @moon_hdbscan.InvalidParameter(_) => got_param = true
    _ => ()
  }
  assert_true(got_param)

  // Asymmetric precomputed matrix
  let mut got_asym = false
  try {
    let cfg = @moon_hdbscan.Config::new(min_cluster_size=2, min_samples=Some(2))
    let _ = @moon_hdbscan.fit_precomputed([[0.0, 1.0], [2.0, 0.0]], config=cfg)
  } catch {
    @moon_hdbscan.InvalidDistanceMatrix(_) => got_asym = true
    _ => ()
  }
  assert_true(got_asym)

  // Resource budget exceeded
  let mut got_budget = false
  try {
    let b = @moon_hdbscan.ResourceBudget::new(max_points=2)
    let cfg = @moon_hdbscan.Config::new(
      min_cluster_size=2,
      min_samples=Some(2),
      budget=b,
    )
    let _ = @moon_hdbscan.fit([[0.0], [1.0], [2.0]], config=cfg)
  } catch {
    @moon_hdbscan.BudgetExceeded(_) => got_budget = true
    _ => ()
  }
  assert_true(got_budget)
}

///|
test "caller mutation of input arrays and returned copies cannot affect model" {
  let pts = [
    [0.0, 0.0],
    [0.1, 0.0],
    [0.0, 0.1],
    [5.0, 5.0],
    [5.1, 5.0],
    [5.0, 5.1],
  ]
  let cfg = @moon_hdbscan.Config::new(min_cluster_size=3, min_samples=Some(2))
  let model = @moon_hdbscan.fit(pts, config=cfg)
  let orig_labels = model.labels()
  pts[0][0] = 999.0
  let copy_labels = model.labels()
  copy_labels[0] = 42
  assert_eq(model.labels(), orig_labels)
}
