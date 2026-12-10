///|
/// Scenario 1: Multi-density clustering + GLOSH outlier ranking + DBCV validation.
fn main {
  // Dense cluster near (0, 0), wider cluster near (8, 0), and 3 background outliers.
  let points : Array[Array[Double]] = []
  for i = 0; i < 36; i = i + 1 {
    let row = (i / 6).to_double() * 0.05
    let col = (i % 6).to_double() * 0.05
    points.push([row, col])
  }
  for i = 0; i < 36; i = i + 1 {
    let row = 8.0 + (i / 6).to_double() * 0.45
    let col = (i % 6).to_double() * 0.45
    points.push([row, col])
  }
  // Background outliers far from both clusters.
  points.push([4.0, 12.0])
  points.push([-9.0, 10.0])
  points.push([22.0, -14.0])

  try {
    let cfg = @moon_hdbscan.Config::new(
      min_cluster_size=8,
      min_samples=Some(5),
      metric=Euclidean,
      selection_method=Eom,
      algorithm=Auto,
    )
    let model = @moon_hdbscan.fit(points, config=cfg)
    let labels = model.labels()
    let glosh = model.outlier_scores()
    let quality = model.dbcv()

    let mut noise_count = 0
    for l in labels {
      if l == -1 {
        noise_count += 1
      }
    }
    println("=== Example 1: Multi-Density Clustering + GLOSH + DBCV ===")
    println(
      "points=\{model.n_points()} clusters=\{model.n_clusters()} noise=\{noise_count}",
    )
    println(
      "algorithm=\{model.algorithm_used().to_repr()} evals=\{model.distance_evals()}",
    )
    println("dbcv_defined=\{quality.defined} dbcv_score=\{quality.score}")
    println(
      "outlier_glosh=[\{glosh[72]}, \{glosh[73]}, \{glosh[74]}] core_glosh=\{glosh[14]}",
    )
  } catch {
    err => println("error: \{err.to_repr()}")
  }
}
