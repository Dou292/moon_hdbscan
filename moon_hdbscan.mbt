///|
/// Selects the concrete MST backend for a feature-matrix fit.
fn resolve_feature_algorithm(
  cfg : Config,
  n : Int32,
  d : Int32,
) -> MstAlgorithm raise HdbscanError {
  match cfg.algorithm {
    Prim => Prim
    KdTreeBoruvka => {
      if !metric_supports_kdtree(cfg.metric) {
        raise InvalidParameter(
          "KdTreeBoruvka requires a coordinate Minkowski-family metric (not Cosine)",
        )
      }
      KdTreeBoruvka
    }
    Auto =>
      if metric_supports_kdtree(cfg.metric) && d <= 16 && n >= 64 {
        KdTreeBoruvka
      } else {
        Prim
      }
  }
}

///|
/// Fits an HDBSCAN clustering model to a dense N x D feature matrix.
/// Input arrays are never mutated.
///
/// # Example
/// ```mbt check
/// test {
///   let pts = [
///     [0.0, 0.0],
///     [0.1, 0.0],
///     [0.0, 0.1],
///     [0.1, 0.1],
///     [5.0, 5.0],
///     [5.1, 5.0],
///     [5.0, 5.1],
///     [5.1, 5.1],
///     [20.0, 20.0],
///   ]
///   let cfg = @moon_hdbscan.Config::new(min_cluster_size=3, min_samples=Some(3))
///   let model = @moon_hdbscan.fit(pts, config=cfg)
///   inspect(model.n_clusters(), content="2")
///   inspect(model.labels()[8], content="-1")
/// }
/// ```
pub fn fit(
  points : Array[Array[Double]],
  config~ : Config = Config::default(),
) -> ClusterModel raise HdbscanError {
  validate_config(config)
  let (n, d) = validate_feature_matrix(points, config)
  let alg = resolve_feature_algorithm(config, n, d)
  let cloned = clone_feature_matrix(points)
  let eff_ms = config.effective_min_samples()

  let (core, mst_edges, total_evals, built_tree) = match alg {
    KdTreeBoruvka =>
      build_core_and_mst_kdtree_boruvka(
        cloned,
        d,
        eff_ms,
        config.metric,
        config.alpha,
      )
    Prim | Auto => {
      let (c, c_evals) = compute_core_distances_features(
        cloned,
        eff_ms,
        config.metric,
      )
      let (edges, m_evals) = build_mst_prim_features(
        cloned,
        c,
        config.metric,
        config.alpha,
      )
      (c, edges, c_evals + m_evals, None)
    }
  }

  let linkage = build_single_linkage(n, mst_edges)
  let (condensed, num_clusters) = build_condensed_tree(
    n,
    linkage,
    config.min_cluster_size,
  )
  let ext = extract_clusters(n, condensed, num_clusters, config)
  let glosh = compute_glosh_scores(n, condensed, num_clusters)
  let centroids = compute_centroids(cloned, ext.labels, ext.n_clusters, d)
  let medoids = compute_medoids_features(
    cloned,
    ext.labels,
    ext.probabilities,
    ext.n_clusters,
    config.metric,
  )

  let (pred_tree, pred_node_core_min) = match built_tree {
    Some(tree) =>
      if ext.n_clusters > 0 && !tree.nodes.is_empty() {
        (Some(tree), precompute_clustered_node_core_min(tree, core, ext.labels))
      } else {
        (None, [])
      }
    None => (None, [])
  }

  {
    n_points: n,
    n_features: d,
    n_clusters: ext.n_clusters,
    config,
    algorithm_used: alg,
    precomputed: false,
    labels: ext.labels,
    probabilities: ext.probabilities,
    outlier_scores: glosh,
    core_distances: core,
    cluster_persistence: ext.cluster_persistence,
    mst_edges,
    single_linkage: linkage,
    condensed_tree: condensed,
    selected_cluster_ids: ext.selected_cluster_ids,
    selected_birth_lambdas: ext.selected_birth_lambdas,
    selected_max_lambdas: ext.selected_max_lambdas,
    centroids,
    medoids,
    distance_evals: total_evals,
    training_points: cloned,
    pred_tree,
    pred_node_core_min,
  }
}

///|
/// Fits an HDBSCAN clustering model to a validated symmetric N x N non-negative distance matrix.
/// Input arrays are never mutated.
pub fn fit_precomputed(
  distance_matrix : Array[Array[Double]],
  config~ : Config = Config::default(),
) -> ClusterModel raise HdbscanError {
  validate_config(config)
  match config.algorithm {
    KdTreeBoruvka =>
      raise InvalidParameter(
        "KdTreeBoruvka cannot be used with a precomputed distance matrix; use Auto or Prim",
      )
    _ => ()
  }
  let n = validate_distance_matrix(distance_matrix, config)
  let eff_ms = config.effective_min_samples()

  let (core, core_reads) = compute_core_distances_precomputed(
    distance_matrix, eff_ms,
  )
  let (mst_edges, mst_reads) = build_mst_prim_precomputed(
    distance_matrix,
    core,
    config.alpha,
  )
  let linkage = build_single_linkage(n, mst_edges)
  let (condensed, num_clusters) = build_condensed_tree(
    n,
    linkage,
    config.min_cluster_size,
  )
  let ext = extract_clusters(n, condensed, num_clusters, config)
  let glosh = compute_glosh_scores(n, condensed, num_clusters)
  let medoids = compute_medoids_precomputed(
    distance_matrix,
    ext.labels,
    ext.probabilities,
    ext.n_clusters,
  )

  {
    n_points: n,
    n_features: 0,
    n_clusters: ext.n_clusters,
    config,
    algorithm_used: Prim,
    precomputed: true,
    labels: ext.labels,
    probabilities: ext.probabilities,
    outlier_scores: glosh,
    core_distances: core,
    cluster_persistence: ext.cluster_persistence,
    mst_edges,
    single_linkage: linkage,
    condensed_tree: condensed,
    selected_cluster_ids: ext.selected_cluster_ids,
    selected_birth_lambdas: ext.selected_birth_lambdas,
    selected_max_lambdas: ext.selected_max_lambdas,
    centroids: [],
    medoids,
    distance_evals: core_reads + mst_reads,
    training_points: [],
    pred_tree: None,
    pred_node_core_min: [],
  }
}
