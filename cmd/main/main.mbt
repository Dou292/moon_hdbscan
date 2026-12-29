///|
fn format_ints(xs : Array[Int32]) -> String {
  let sb = StringBuilder()
  sb.write_char('[')
  for i = 0; i < xs.length(); i = i + 1 {
    if i > 0 {
      sb.write_string(", ")
    }
    sb.write_string(xs[i].to_string())
  }
  sb.write_char(']')
  sb.to_string()
}

///|
fn main {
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
  try {
    let cfg = @moon_hdbscan.Config::new(min_cluster_size=3, min_samples=Some(3))
    let model = @moon_hdbscan.fit(pts, config=cfg)
    println("Dou292/moon_hdbscan quick demo")
    println("points=\{model.n_points()} clusters=\{model.n_clusters()}")
    println("labels=\{format_ints(model.labels())}")
    println("medoids=\{format_ints(model.medoids())}")
  } catch {
    err => println("error: \{err.to_repr()}")
  }
}
