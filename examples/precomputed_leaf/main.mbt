///|
/// Scenario 2: Custom symmetric precomputed distance matrix + Leaf extraction + exact medoids.
fn build_distance_matrix(pts : Array[Array[Double]]) -> Array[Array[Double]] {
  let n = pts.length()
  Array::makei(n, fn(i) {
    Array::makei(n, fn(j) {
      if i == j {
        0.0
      } else {
        // Manhattan distance demonstrating custom metric passed via precomputed matrix.
        let mut s = 0.0
        for d = 0; d < pts[i].length(); d = d + 1 {
          s += (pts[i][d] - pts[j][d]).abs()
        }
        s
      }
    })
  })
}

///|
fn main {
  // Three tight topic groups plus two unrelated items.
  let raw : Array[Array[Double]] = [
    [0.0, 0.0],
    [0.1, 0.0],
    [0.0, 0.1],
    [0.1, 0.1],
    [0.05, 0.05],
    [2.0, 0.0],
    [2.1, 0.0],
    [2.0, 0.1],
    [2.1, 0.1],
    [2.05, 0.05],
    [10.0, 10.0],
    [10.1, 10.0],
    [10.0, 10.1],
    [10.1, 10.1],
    [10.05, 10.05],
    [25.0, -5.0],
    [-12.0, 18.0],
  ]
  let matrix = build_distance_matrix(raw)

  try {
    let cfg_leaf = @moon_hdbscan.Config::new(
      min_cluster_size=4,
      min_samples=Some(3),
      selection_method=Leaf,
    )
    let m_leaf = @moon_hdbscan.fit_precomputed(matrix, config=cfg_leaf)

    // Hybrid HDBSCAN(epsilon): merges subclusters closer than epsilon = 3.0.
    let cfg_eps = @moon_hdbscan.Config::new(
      min_cluster_size=4,
      min_samples=Some(3),
      selection_method=Leaf,
      cluster_selection_epsilon=3.0,
    )
    let m_eps = @moon_hdbscan.fit_precomputed(matrix, config=cfg_eps)

    println("=== Example 2: Precomputed Matrix + Leaf & Hybrid Epsilon ===")
    println(
      "leaf_clusters=\{m_leaf.n_clusters()} medoids_count=\{m_leaf.medoids().length()}",
    )
    println("hybrid_eps3_clusters=\{m_eps.n_clusters()}")
  } catch {
    err => println("error: \{err.to_repr()}")
  }
}
