///|
/// Fits an HDBSCAN clustering model to a dense N x D feature matrix.
/// Input arrays are never mutated.
pub fn fit(
  points : Array[Array[Double]],
  config? : Config = Config::default(),
) -> ClusterModel raise HdbscanError {
  validate_config(config)
  let (n, d) = validate_feature_matrix(points, config)
  let cloned = clone_feature_matrix(points)
  let eff_ms = config.effective_min_samples()

  let (core, core_evals) = compute_core_distances_features(
    cloned,
    eff_ms,
    config.metric,
  )
  let (mst_edges, mst_evals) = build_mst_prim_features(
    cloned,
    core,
    config.metric,
    config.alpha,
  )
  let linkage = build_single_linkage(n, mst_edges)
  let (condensed, num_clusters) = build_condensed_tree(
    n,
    linkage,
    config.min_cluster_size,
  )
  let ext = extract_clusters(n, condensed, num_clusters, config)
  let centroids = compute_centroids(cloned, ext.labels, ext.n_clusters, d)
  let medoids = compute_medoids_features(
    cloned,
    ext.labels,
    ext.probabilities,
    ext.n_clusters,
    config.metric,
  )

  {
    n_points: n,
    n_features: d,
    n_clusters: ext.n_clusters,
    config,
    precomputed: false,
    labels: ext.labels,
    probabilities: ext.probabilities,
    core_distances: core,
    cluster_persistence: ext.cluster_persistence,
    mst_edges,
    single_linkage: linkage,
    condensed_tree: condensed,
    selected_cluster_ids: ext.selected_cluster_ids,
    centroids,
    medoids,
    distance_evals: core_evals + mst_evals,
  }
}

///|
/// Fits an HDBSCAN clustering model to a validated symmetric N x N non-negative distance matrix.
/// Input arrays are never mutated.
pub fn fit_precomputed(
  distance_matrix : Array[Array[Double]],
  config? : Config = Config::default(),
) -> ClusterModel raise HdbscanError {
  validate_config(config)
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
    precomputed: true,
    labels: ext.labels,
    probabilities: ext.probabilities,
    core_distances: core,
    cluster_persistence: ext.cluster_persistence,
    mst_edges,
    single_linkage: linkage,
    condensed_tree: condensed,
    selected_cluster_ids: ext.selected_cluster_ids,
    centroids: [],
    medoids,
    distance_evals: core_reads + mst_reads,
  }
}
