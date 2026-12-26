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

///|
test "KdTreeBoruvka matches Prim exactly across metrics, duplicates, and Auto routing" {
  // Deterministic 72-point 3D dataset (2 clusters + outliers + duplicates) so Auto selects KdTreeBoruvka.
  let pts : Array[Array[Double]] = []
  for i = 0; i < 34; i = i + 1 {
    let t = i.to_double() * 0.03
    pts.push([t, (t * 2.0).abs() * 0.5, t * 0.4])
  }
  // Exact duplicates inside cluster 0
  pts.push([0.0, 0.0, 0.0])
  pts.push([0.0, 0.0, 0.0])
  for i = 0; i < 34; i = i + 1 {
    let t = i.to_double() * 0.04
    pts.push([12.0 + t, -8.0 + t * 0.7, 5.0 - t * 0.3])
  }
  // Two far outliers
  pts.push([40.0, 40.0, 40.0])
  pts.push([-30.0, 25.0, -20.0])

  let metrics : Array[@moon_hdbscan.Metric] = [
    Euclidean,
    SquaredEuclidean,
    Manhattan,
    Chebyshev,
    Minkowski(3.0),
  ]
  for metric in metrics {
    let cfg_prim = @moon_hdbscan.Config::new(
      min_cluster_size=6,
      min_samples=Some(4),
      metric~,
      algorithm=Prim,
    )
    let cfg_kd = @moon_hdbscan.Config::new(
      min_cluster_size=6,
      min_samples=Some(4),
      metric~,
      algorithm=KdTreeBoruvka,
    )
    let m_prim = @moon_hdbscan.fit(pts, config=cfg_prim)
    let m_kd = @moon_hdbscan.fit(pts, config=cfg_kd)
    assert_eq(m_prim.algorithm_used(), @moon_hdbscan.Prim)
    assert_eq(m_kd.algorithm_used(), @moon_hdbscan.KdTreeBoruvka)
    assert_eq(m_prim.n_clusters(), 2)
    assert_eq(m_kd.n_clusters(), 2)
    assert_true(
      approx_eq(
        m_prim.mst_total_weight(),
        m_kd.mst_total_weight(),
        1.0e-10 * (1.0 + m_prim.mst_total_weight()),
      ),
    )
    let cp = m_prim.core_distances()
    let ck = m_kd.core_distances()
    for i = 0; i < pts.length(); i = i + 1 {
      assert_true(approx_eq(cp[i], ck[i], 1.0e-11 * (1.0 + cp[i])))
    }
    assert_eq(m_kd.labels()[70], -1)
    assert_eq(m_kd.labels()[71], -1)
  }

  // Auto chooses KdTreeBoruvka for 72x3 Euclidean, and Prim for Cosine.
  let m_auto_euc = @moon_hdbscan.fit(
    pts,
    config=@moon_hdbscan.Config::new(min_cluster_size=6, min_samples=Some(4)),
  )
  assert_eq(m_auto_euc.algorithm_used(), @moon_hdbscan.KdTreeBoruvka)

  let m_auto_cos = @moon_hdbscan.fit(
    pts,
    config=@moon_hdbscan.Config::new(
      min_cluster_size=6,
      min_samples=Some(4),
      metric=Cosine,
    ),
  )
  assert_eq(m_auto_cos.algorithm_used(), @moon_hdbscan.Prim)

  // Explicitly requesting KdTreeBoruvka with Cosine raises InvalidParameter.
  let mut rejected = false
  try {
    let _ = @moon_hdbscan.fit(
      pts,
      config=@moon_hdbscan.Config::new(
        min_cluster_size=6,
        metric=Cosine,
        algorithm=KdTreeBoruvka,
      ),
    )
  } catch {
    @moon_hdbscan.InvalidParameter(_) => rejected = true
    _ => ()
  }
  assert_true(rejected)
}

///|
test "GLOSH outlier scores rank global and local outliers above tight core points" {
  let pts : Array[Array[Double]] = [
    // Tight cluster 0 around (0, 0)
    [0.0, 0.0],
    [0.05, 0.0],
    [0.0, 0.05],
    [0.05, 0.05],
    [0.025, 0.025],
    [0.025, -0.025],
    // Local fringe outlier near cluster 0
    [0.9, 0.9],
    // Cluster 1 around (10, 10)
    [10.0, 10.0],
    [10.2, 10.0],
    [10.0, 10.2],
    [10.2, 10.2],
    [10.1, 10.1],
    [10.1, 9.9],
    // Global outlier
    [-25.0, 30.0],
  ]
  let cfg = @moon_hdbscan.Config::new(min_cluster_size=4, min_samples=Some(3))
  let model = @moon_hdbscan.fit(pts, config=cfg)
  let scores = model.outlier_scores()
  assert_eq(scores.length(), pts.length())
  for s in scores {
    assert_true(!s.is_nan() && !s.is_inf() && s >= 0.0 && s <= 1.0)
  }
  // Global outlier (index 13) and local outlier (index 6) should have strictly higher GLOSH
  // than tight core points (indices 0..5).
  assert_true(scores[13] > 0.9)
  assert_true(scores[6] > 0.8)
  for i = 0; i < 6; i = i + 1 {
    assert_true(scores[i] < 0.4)
  }
}

///|
test "out-of-sample predict assigns inliers accurately, rejects drift, and preserves immutability" {
  let pts : Array[Array[Double]] = [
    [0.0, 0.0],
    [0.1, 0.0],
    [0.0, 0.1],
    [0.1, 0.1],
    [0.05, 0.05],
    [8.0, 8.0],
    [8.1, 8.0],
    [8.0, 8.1],
    [8.1, 8.1],
    [8.05, 8.05],
    [30.0, -20.0],
  ]
  let cfg = @moon_hdbscan.Config::new(min_cluster_size=3, min_samples=Some(3))
  let model = @moon_hdbscan.fit(pts, config=cfg)
  let c0 = model.labels()[0]
  let c1 = model.labels()[5]
  let snap_labels = model.labels()
  let snap_probs = model.probabilities()

  let preds = model.predict_batch([
    [0.04, 0.04], // inside cluster 0
    [8.06, 8.04], // inside cluster 1
    [50.0, 50.0], // far drift outlier
  ])
  assert_eq(preds.length(), 3)
  assert_eq(preds[0].label, c0)
  assert_true(preds[0].probability > 0.7)
  assert_eq(preds[1].label, c1)
  assert_true(preds[1].probability > 0.7)
  assert_eq(preds[2].label, -1)
  assert_true(approx_eq(preds[2].probability, 0.0, 1.0e-12))

  // Model remains completely unchanged after predictions.
  assert_eq(model.labels(), snap_labels)
  assert_eq(model.probabilities(), snap_probs)

  // Dimension mismatch and NaN are rejected cleanly.
  let mut bad_dim = false
  try {
    let _ = model.predict_point([1.0, 2.0, 3.0])
  } catch {
    @moon_hdbscan.DimensionMismatch(_) => bad_dim = true
    _ => ()
  }
  assert_true(bad_dim)

  // Precomputed model rejects predict_point with ModelMismatch.
  let mat = [[0.0, 1.0, 5.0], [1.0, 0.0, 5.0], [5.0, 5.0, 0.0]]
  let m_prec = @moon_hdbscan.fit_precomputed(
    mat,
    config=@moon_hdbscan.Config::new(min_cluster_size=2, min_samples=Some(2)),
  )
  let mut got_mismatch = false
  try {
    let _ = m_prec.predict_point([0.0, 0.0])
  } catch {
    @moon_hdbscan.ModelMismatch(_) => got_mismatch = true
    _ => ()
  }
  assert_true(got_mismatch)
}

///|
test "DBCV scores well-separated clusters positively and scrambled labels negatively" {
  let pts : Array[Array[Double]] = [
    [0.0, 0.0],
    [0.1, 0.0],
    [0.0, 0.1],
    [0.1, 0.1],
    [0.05, 0.05],
    [0.02, 0.08],
    [10.0, 10.0],
    [10.1, 10.0],
    [10.0, 10.1],
    [10.1, 10.1],
    [10.05, 10.05],
    [10.02, 10.08],
  ]
  let cfg = @moon_hdbscan.Config::new(min_cluster_size=4, min_samples=Some(3))
  let model = @moon_hdbscan.fit(pts, config=cfg)
  let good = model.dbcv()
  assert_true(good.defined)
  assert_eq(good.valid_clusters, 2)
  assert_eq(good.noise_count, 0)
  assert_true(good.score > 0.8 && good.score <= 1.0)

  // Intentionally scrambled labels interleaving both clusters should yield negative DBCV.
  let bad_labels = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
  let bad = @moon_hdbscan.dbcv(pts, bad_labels)
  assert_true(bad.defined)
  assert_true(bad.score < 0.0 && bad.score >= -1.0)

  // All-noise clustering reports defined = false.
  let noise = @moon_hdbscan.dbcv(pts, Array::make(pts.length(), -1))
  assert_true(!noise.defined)
  assert_eq(noise.valid_clusters, 0)
  assert_eq(noise.noise_count, 12)
}

///|
test "condensed tree satisfies monotonicity, size conservation, and EOM antichain invariants" {
  // Hierarchical 3-group dataset: two close sub-clusters (A1, A2) + one distant cluster B + noise.
  let pts : Array[Array[Double]] = []
  for i = 0; i < 6; i = i + 1 {
    let f = i.to_double() * 0.04
    pts.push([f, f * 0.5])
  }
  for i = 0; i < 6; i = i + 1 {
    let f = i.to_double() * 0.04
    pts.push([1.0 + f, f * 0.5])
  }
  for i = 0; i < 6; i = i + 1 {
    let f = i.to_double() * 0.05
    pts.push([10.0 + f, 10.0 + f * 0.5])
  }
  pts.push([30.0, -15.0])
  pts.push([-20.0, 25.0])

  let n = pts.length()
  let cfg = @moon_hdbscan.Config::new(min_cluster_size=4, min_samples=Some(3))
  let model = @moon_hdbscan.fit(pts, config=cfg)

  // 1. Single-linkage distances are non-decreasing and final size == N.
  let sl = model.single_linkage()
  assert_eq(sl.length(), n - 1)
  for i = 1; i < sl.length(); i = i + 1 {
    assert_true(sl[i].distance >= sl[i - 1].distance)
  }
  assert_eq(sl[sl.length() - 1].size, n)

  // 2. Condensed tree: every point 0..N-1 appears exactly once as a child;
  //    child cluster birth lambda >= parent cluster birth lambda.
  let ct = model.condensed_tree()
  let seen_point = Array::make(n, 0)
  let mut max_cid = n
  for e in ct {
    if e.parent > max_cid {
      max_cid = e.parent
    }
    if e.child >= n && e.child > max_cid {
      max_cid = e.child
    }
  }
  let num_c = max_cid - n + 1
  let birth = Array::make(num_c, 0.0)
  let parent_of = Array::make(num_c, -1)
  for e in ct {
    if e.child < n {
      seen_point[e.child] += 1
      assert_eq(e.child_size, 1)
    } else {
      let c_idx = e.child - n
      birth[c_idx] = e.lambda_val
      parent_of[c_idx] = e.parent - n
      assert_true(e.child_size >= 4)
    }
  }
  for p = 0; p < n; p = p + 1 {
    assert_eq(seen_point[p], 1)
  }
  for idx = 1; idx < num_c; idx = idx + 1 {
    let p_idx = parent_of[idx]
    assert_true(p_idx >= 0)
    if p_idx > 0 {
      assert_true(birth[idx] >= birth[p_idx])
    }
  }

  // 3. Selected clusters form a valid antichain (no selected cluster is an ancestor of another).
  let sel = model.selected_cluster_ids()
  assert_true(sel.length() >= 2)
  for s in sel {
    let mut cur = parent_of[s - n]
    while cur >= 0 {
      assert_true(!sel.contains(n + cur))
      cur = parent_of[cur]
    }
  }
}

///|
test "max_cluster_size prevents oversized parent selection in EOM" {
  // Two sub-clusters of size 6 each (combined size 12) + distant cluster of size 6.
  let pts : Array[Array[Double]] = []
  for i = 0; i < 6; i = i + 1 {
    pts.push([i.to_double() * 0.03, 0.0])
  }
  for i = 0; i < 6; i = i + 1 {
    pts.push([0.6 + i.to_double() * 0.03, 0.0])
  }
  for i = 0; i < 6; i = i + 1 {
    pts.push([12.0 + i.to_double() * 0.03, 0.0])
  }
  let cfg = @moon_hdbscan.Config::new(
    min_cluster_size=4,
    min_samples=Some(3),
    max_cluster_size=Some(8),
  )
  let model = @moon_hdbscan.fit(pts, config=cfg)
  assert_eq(model.n_clusters(), 3)
  let counts = Array::make(model.n_clusters(), 0)
  for l in model.labels() {
    if l >= 0 {
      counts[l] += 1
    }
  }
  for c in counts {
    assert_true(c <= 8)
  }
}

///|
test "metrics avoid overflow and underflow on extreme magnitudes across Prim and KdTreeBoruvka" {
  // Cosine distance on ~1e200 and ~1e-200 vectors must stay finite and exact.
  let cos_hi_same = @moon_hdbscan.pairwise_distance(
    [3.0e200, 4.0e200],
    [6.0e200, 8.0e200],
    Cosine,
  )
  assert_true(!cos_hi_same.is_nan() && !cos_hi_same.is_inf())
  assert_true(approx_eq(cos_hi_same, 0.0, 1.0e-12))

  let cos_hi_opp = @moon_hdbscan.pairwise_distance(
    [1.0e200, -1.0e200],
    [-2.0e200, 2.0e200],
    Cosine,
  )
  assert_true(approx_eq(cos_hi_opp, 2.0, 1.0e-12))

  let cos_lo = @moon_hdbscan.pairwise_distance(
    [1.0e-200, 0.0],
    [0.0, 2.0e-200],
    Cosine,
  )
  assert_true(approx_eq(cos_lo, 1.0, 1.0e-12))

  // Euclidean & Minkowski(10.0) on extreme magnitudes must not overflow to +Inf or underflow to 0.
  let euc_hi = @moon_hdbscan.pairwise_distance(
    [0.0, 0.0],
    [3.0e200, 4.0e200],
    Euclidean,
  )
  assert_true(!euc_hi.is_inf() && (euc_hi / 5.0e200 - 1.0).abs() < 1.0e-12)

  let euc_lo = @moon_hdbscan.pairwise_distance(
    [0.0, 0.0],
    [3.0e-200, 4.0e-200],
    Euclidean,
  )
  assert_true(euc_lo > 0.0 && (euc_lo / 5.0e-200 - 1.0).abs() < 1.0e-12)

  let mink_hi = @moon_hdbscan.pairwise_distance(
    [0.0, 0.0],
    [1.0e40, 1.0e40],
    Minkowski(10.0),
  )
  let expected_mink = 1.0e40 * @math.pow(2.0, 0.1)
  assert_true(
    !mink_hi.is_inf() && (mink_hi / expected_mink - 1.0).abs() < 1.0e-12,
  )

  // Full Prim vs KdTreeBoruvka fit at 1e200 scale with 28 points (> leaf_size=24) so
  // both point_to_box_dist and box_to_box_dist overflow-rescaling paths execute.
  let s = 1.0e200
  let pts : Array[Array[Double]] = []
  for i = 0; i < 13; i = i + 1 {
    let f = i.to_double() * 0.01 * s
    pts.push([f, (i % 3).to_double() * 0.01 * s])
  }
  for i = 0; i < 13; i = i + 1 {
    let f = i.to_double() * 0.01 * s
    pts.push([5.0 * s + f, 5.0 * s + (i % 3).to_double() * 0.01 * s])
  }
  pts.push([20.0 * s, 20.0 * s])
  pts.push([-15.0 * s, 20.0 * s])
  let m_prim = @moon_hdbscan.fit(
    pts,
    config=@moon_hdbscan.Config::new(
      min_cluster_size=5,
      min_samples=Some(3),
      algorithm=Prim,
    ),
  )
  let m_kd = @moon_hdbscan.fit(
    pts,
    config=@moon_hdbscan.Config::new(
      min_cluster_size=5,
      min_samples=Some(3),
      algorithm=KdTreeBoruvka,
    ),
  )
  assert_eq(m_prim.n_clusters(), 2)
  assert_eq(m_kd.n_clusters(), 2)
  assert_eq(m_prim.labels()[26], -1)
  assert_eq(m_kd.labels()[26], -1)
  assert_eq(m_prim.labels()[27], -1)
  assert_eq(m_kd.labels()[27], -1)
  assert_true(
    (m_prim.mst_total_weight() / m_kd.mst_total_weight() - 1.0).abs() < 1.0e-12,
  )
}

///|
test "fit_precomputed is invariant under transpose for tolerance-level asymmetry" {
  let eps = 4.0e-13
  let m = [
    [0.0, 0.1, 0.1 + eps, 4.0, 4.0 - eps, 4.0],
    [0.1 + eps, 0.0, 0.1, 4.0, 4.0, 4.0 + eps],
    [0.1, 0.1 + eps, 0.0, 4.0 + eps, 4.0, 4.0],
    [4.0 - eps, 4.0, 4.0, 0.0, 0.2, 0.2 + eps],
    [4.0, 4.0 + eps, 4.0, 0.2 + eps, 0.0, 0.2],
    [4.0, 4.0, 4.0 - eps, 0.2, 0.2 + eps, 0.0],
  ]
  let mt = Array::makei(6, fn(i) { Array::makei(6, fn(j) { m[j][i] }) })
  let cfg = @moon_hdbscan.Config::new(min_cluster_size=3, min_samples=Some(2))
  let r1 = @moon_hdbscan.fit_precomputed(m, config=cfg)
  let r2 = @moon_hdbscan.fit_precomputed(mt, config=cfg)
  assert_eq(r1.labels(), r2.labels())
  assert_eq(r1.core_distances(), r2.core_distances())
  assert_true(approx_eq(r1.mst_total_weight(), r2.mst_total_weight(), 0.0))
}

///|
test "MstAlgorithm::Auto routes strictly by metric, dimension <= 16, and n >= 64" {
  // 64 points x 16D with Euclidean -> KdTreeBoruvka
  let p_64_16 = Array::makei(64, fn(i) {
    let g = if i < 32 { 0.0 } else { 10.0 }
    Array::makei(16, fn(j) {
      g + (i % 8).to_double() * 0.05 + j.to_double() * 0.01
    })
  })
  let m1 = @moon_hdbscan.fit(
    p_64_16,
    config=@moon_hdbscan.Config::new(min_cluster_size=5, min_samples=Some(3)),
  )
  assert_eq(m1.algorithm_used(), @moon_hdbscan.KdTreeBoruvka)

  // 63 points x 2D -> Prim (below n >= 64 threshold)
  let p_63_2 = Array::makei(63, fn(i) {
    let g = if i < 31 { 0.0 } else { 10.0 }
    [g + (i % 7).to_double() * 0.05, (i / 7).to_double() * 0.05]
  })
  let m2 = @moon_hdbscan.fit(
    p_63_2,
    config=@moon_hdbscan.Config::new(min_cluster_size=5, min_samples=Some(3)),
  )
  assert_eq(m2.algorithm_used(), @moon_hdbscan.Prim)

  // 64 points x 17D -> Prim (above d <= 16 threshold)
  let p_64_17 = Array::makei(64, fn(i) {
    let g = if i < 32 { 0.0 } else { 10.0 }
    Array::makei(17, fn(j) {
      g + (i % 8).to_double() * 0.05 + j.to_double() * 0.01
    })
  })
  let m3 = @moon_hdbscan.fit(
    p_64_17,
    config=@moon_hdbscan.Config::new(min_cluster_size=5, min_samples=Some(3)),
  )
  assert_eq(m3.algorithm_used(), @moon_hdbscan.Prim)

  // 64 points x 4D with Cosine -> Prim (non-Minkowski)
  let p_64_4 = Array::makei(64, fn(i) {
    if i < 32 {
      [1.0 + (i % 5).to_double() * 0.01, 0.05, 0.02, 0.01]
    } else {
      [0.01, 0.02, 1.0 + (i % 5).to_double() * 0.01, 0.05]
    }
  })
  let m4 = @moon_hdbscan.fit(
    p_64_4,
    config=@moon_hdbscan.Config::new(
      min_cluster_size=5,
      min_samples=Some(3),
      metric=Cosine,
    ),
  )
  assert_eq(m4.algorithm_used(), @moon_hdbscan.Prim)
}

///|
test "KD-Tree accelerated predict_batch matches linear Prim prediction bit-for-bit across metrics" {
  let pts : Array[Array[Double]] = []
  for i = 0; i < 20; i = i + 1 {
    pts.push([(i % 5).to_double() * 0.05, (i / 5).to_double() * 0.05])
  }
  for i = 0; i < 20; i = i + 1 {
    pts.push([
      6.0 + (i % 5).to_double() * 0.05,
      6.0 + (i / 5).to_double() * 0.05,
    ])
  }
  for i = 0; i < 20; i = i + 1 {
    pts.push([
      -6.0 + (i % 5).to_double() * 0.05,
      6.0 + (i / 5).to_double() * 0.05,
    ])
  }
  // Background noise points to exercise pure-noise KD-Tree subtrees.
  pts.push([30.0, 30.0])
  pts.push([-30.0, -30.0])
  pts.push([30.0, -30.0])
  pts.push([-30.0, 30.0])

  let queries = [
    [0.08, 0.06],
    [6.1, 6.1],
    [-5.9, 6.05],
    [0.0, 0.0],
    [3.0, 3.0],
    [50.0, -50.0],
  ]
  let metrics : Array[@moon_hdbscan.Metric] = [
    Euclidean,
    SquaredEuclidean,
    Manhattan,
    Chebyshev,
    Minkowski(3.0),
  ]
  for m in metrics {
    let mp = @moon_hdbscan.fit(
      pts,
      config=@moon_hdbscan.Config::new(
        min_cluster_size=6,
        min_samples=Some(4),
        metric=m,
        algorithm=Prim,
      ),
    )
    let mk = @moon_hdbscan.fit(
      pts,
      config=@moon_hdbscan.Config::new(
        min_cluster_size=6,
        min_samples=Some(4),
        metric=m,
        algorithm=KdTreeBoruvka,
      ),
    )
    assert_eq(mp.labels(), mk.labels())
    let qp = mp.predict_batch(queries)
    let qk = mk.predict_batch(queries)
    assert_eq(qp.length(), qk.length())
    for i = 0; i < qp.length(); i = i + 1 {
      assert_eq(qp[i].label, qk[i].label)
      assert_true(approx_eq(qp[i].probability, qk[i].probability, 1.0e-12))
      assert_true(
        approx_eq(qp[i].attach_distance, qk[i].attach_distance, 1.0e-12),
      )
    }
  }

  // All-noise model still returns finite attach_distance and -1 label on predict_point.
  let small = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]
  let m_noise = @moon_hdbscan.fit(
    small,
    config=@moon_hdbscan.Config::new(min_cluster_size=4, min_samples=Some(2)),
  )
  assert_eq(m_noise.n_clusters(), 0)
  let p_noise = m_noise.predict_point([0.5, 0.0])
  assert_eq(p_noise.label, -1)
  assert_true(approx_eq(p_noise.probability, 0.0, 1.0e-12))
  assert_true(
    !p_noise.attach_distance.is_inf() && p_noise.attach_distance > 0.0,
  )
}

///|
test "pairwise_distance, dbcv, and extraction edge branches reject invalid inputs cleanly" {
  // pairwise_distance special Minkowski p=1, p=2, SquaredEuclidean, Cosine zero-vectors, and errors
  assert_true(
    approx_eq(
      @moon_hdbscan.pairwise_distance([0.0, 0.0], [3.0, 4.0], Minkowski(1.0)),
      7.0,
      1.0e-12,
    ),
  )
  assert_true(
    approx_eq(
      @moon_hdbscan.pairwise_distance([0.0, 0.0], [3.0, 4.0], Minkowski(2.0)),
      5.0,
      1.0e-12,
    ),
  )
  assert_true(
    approx_eq(
      @moon_hdbscan.pairwise_distance([0.0, 0.0], [3.0, 4.0], SquaredEuclidean),
      25.0,
      1.0e-12,
    ),
  )
  assert_true(
    approx_eq(
      @moon_hdbscan.pairwise_distance([0.0, 0.0], [0.0, 0.0], Cosine),
      0.0,
      1.0e-12,
    ),
  )
  assert_true(
    approx_eq(
      @moon_hdbscan.pairwise_distance([0.0, 0.0], [1.0, 2.0], Cosine),
      1.0,
      1.0e-12,
    ),
  )

  let mut pw_empty = false
  try {
    let _ = @moon_hdbscan.pairwise_distance([], [], Euclidean)
  } catch {
    @moon_hdbscan.EmptyInput(_) => pw_empty = true
    _ => ()
  }
  assert_true(pw_empty)

  let mut pw_dim = false
  try {
    let _ = @moon_hdbscan.pairwise_distance([1.0], [1.0, 2.0], Euclidean)
  } catch {
    @moon_hdbscan.DimensionMismatch(_) => pw_dim = true
    _ => ()
  }
  assert_true(pw_dim)

  let mut pw_p = false
  try {
    let _ = @moon_hdbscan.pairwise_distance([1.0], [2.0], Minkowski(0.5))
  } catch {
    @moon_hdbscan.InvalidParameter(_) => pw_p = true
    _ => ()
  }
  assert_true(pw_p)

  let mut pw_nan = false
  try {
    let _ = @moon_hdbscan.pairwise_distance([0.0 / 0.0], [1.0], Euclidean)
  } catch {
    @moon_hdbscan.NonFiniteValue(_) => pw_nan = true
    _ => ()
  }
  assert_true(pw_nan)

  // DBCV validation errors & duplicate-point cluster (d_min == 0.0)
  let mut dbcv_empty = false
  try {
    let _ = @moon_hdbscan.dbcv([], [])
  } catch {
    @moon_hdbscan.EmptyInput(_) => dbcv_empty = true
    _ => ()
  }
  assert_true(dbcv_empty)

  let mut dbcv_mismatch = false
  try {
    let _ = @moon_hdbscan.dbcv([[0.0], [1.0]], [0])
  } catch {
    @moon_hdbscan.DimensionMismatch(_) => dbcv_mismatch = true
    _ => ()
  }
  assert_true(dbcv_mismatch)

  let mut dbcv_bad_p = false
  try {
    let _ = @moon_hdbscan.dbcv([[0.0], [1.0]], [0, 0], metric=Minkowski(0.5))
  } catch {
    @moon_hdbscan.InvalidParameter(_) => dbcv_bad_p = true
    _ => ()
  }
  assert_true(dbcv_bad_p)

  let mut dbcv_nan = false
  try {
    let _ = @moon_hdbscan.dbcv([[0.0 / 0.0], [1.0]], [0, 0])
  } catch {
    @moon_hdbscan.NonFiniteValue(_) => dbcv_nan = true
    _ => ()
  }
  assert_true(dbcv_nan)

  // Precomputed model rejects ClusterModel::dbcv with ModelMismatch.
  let dmat = [[0.0, 0.1, 5.0], [0.1, 0.0, 5.0], [5.0, 5.0, 0.0]]
  let mp = @moon_hdbscan.fit_precomputed(
    dmat,
    config=@moon_hdbscan.Config::new(
      min_cluster_size=2,
      min_samples=Some(2),
      allow_single_cluster=true,
    ),
  )
  assert_eq(mp.n_clusters(), 1)
  assert_eq(mp.medoids().length(), 1)
  let mut dbcv_mm = false
  try {
    let _ = mp.dbcv()
  } catch {
    @moon_hdbscan.ModelMismatch(_) => dbcv_mm = true
    _ => ()
  }
  assert_true(dbcv_mm)

  // Duplicate points inside two clusters exercise d_min == 0.0 branch in DBCV without NaN.
  let dup_pts = [
    [0.0, 0.0],
    [0.0, 0.0],
    [0.05, 0.0],
    [10.0, 10.0],
    [10.0, 10.0],
    [10.05, 10.0],
  ]
  let dup_rep = @moon_hdbscan.dbcv(dup_pts, [0, 0, 0, 1, 1, 1])
  assert_true(dup_rep.defined && !dup_rep.score.is_nan() && dup_rep.score > 0.5)

  // Leaf + allow_single_cluster + epsilon extraction path
  let blob = [
    [0.0, 0.0],
    [0.1, 0.0],
    [0.0, 0.1],
    [0.1, 0.1],
    [0.05, 0.05],
    [0.02, 0.08],
    [5.0, 5.0],
  ]
  let m_leaf_single = @moon_hdbscan.fit(
    blob,
    config=@moon_hdbscan.Config::new(
      min_cluster_size=3,
      min_samples=Some(3),
      selection_method=Leaf,
      allow_single_cluster=true,
      cluster_selection_epsilon=0.5,
    ),
  )
  assert_eq(m_leaf_single.n_clusters(), 1)
  assert_eq(m_leaf_single.labels()[6], -1)
}
