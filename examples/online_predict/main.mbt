///|
/// Scenario 3: Fit once and classify incoming queries via out-of-sample approximate prediction.
fn main {
  let train : Array[Array[Double]] = [
    // Normal regime A around (1.0, 1.0)
    [1.00, 1.00],
    [1.08, 1.02],
    [0.95, 1.04],
    [1.03, 0.94],
    [1.01, 1.01],
    [0.98, 0.99],
    // Normal regime B around (6.0, -2.0)
    [6.00, -2.00],
    [6.10, -1.92],
    [5.92, -2.05],
    [6.05, -2.11],
    [6.02, -1.98],
    [5.97, -2.02],
    // Training anomaly
    [18.0, 15.0],
  ]

  try {
    let cfg = @moon_hdbscan.Config::new(min_cluster_size=4, min_samples=Some(3))
    let model = @moon_hdbscan.fit(train, config=cfg)

    let incoming : Array[Array[Double]] = [
      [1.02, 0.99], // regime A inlier
      [6.01, -2.03], // regime B inlier
      [25.0, -30.0], // drifted anomaly
    ]
    let preds = model.predict_batch(incoming)

    println("=== Example 3: Online Approximate Prediction ===")
    println("fitted_clusters=\{model.n_clusters()}")
    for i = 0; i < preds.length(); i = i + 1 {
      let pr = preds[i]
      println(
        "query[\{i}] -> label=\{pr.label} prob=\{pr.probability} attach_dist=\{pr.attach_distance}",
      )
    }
  } catch {
    err => println("error: \{err.to_repr()}")
  }
}
