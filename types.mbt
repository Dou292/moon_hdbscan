///|
/// Structured errors returned by all fallible `Dou292/moon_hdbscan` APIs.
#derive(Eq, Debug)
pub suberror HdbscanError {
  EmptyInput(String)
  DimensionMismatch(String)
  NonFiniteValue(String)
  InvalidParameter(String)
  InvalidDistanceMatrix(String)
  BudgetExceeded(String)
  ModelMismatch(String)
}

///|
pub extend HdbscanError with Eq::{not_equal, equal}

///|
pub extend HdbscanError with Debug::{to_repr}

///|
/// Built-in pairwise distance metrics for feature vectors.
#derive(Eq, Debug)
pub(all) enum Metric {
  Euclidean
  SquaredEuclidean
  Manhattan
  Chebyshev
  Cosine
  Minkowski(Double)
}

///|
pub extend Metric with Eq::{not_equal, equal}

///|
pub extend Metric with Debug::{to_repr}

///|
/// Strategy used to extract flat clusters from the condensed cluster tree.
#derive(Eq, Debug)
pub(all) enum SelectionMethod {
  /// Excess of Mass: selects the non-overlapping cut maximizing total cluster stability.
  Eom
  /// Selects all leaf clusters of the condensed tree for finer-grained homogeneous clusters.
  Leaf
}

///|
pub extend SelectionMethod with Eq::{not_equal, equal}

///|
pub extend SelectionMethod with Debug::{to_repr}

///|
/// Minimum spanning tree construction algorithm over the mutual reachability graph.
#derive(Eq, Debug)
pub(all) enum MstAlgorithm {
  /// Automatically chooses `KdTreeBoruvka` for low-dimensional Minkowski-family metrics (`d <= 16`, `n >= 64`) and `Prim` otherwise.
  Auto
  /// Exact O(n)-memory implicit Prim algorithm supporting all metrics and precomputed matrices.
  Prim
  /// KD-Tree + Dual-Tree Boruvka accelerated exact MST for coordinate Minkowski-family metrics.
  KdTreeBoruvka
}

///|
pub extend MstAlgorithm with Eq::{not_equal, equal}

///|
pub extend MstAlgorithm with Debug::{to_repr}

///|
/// Pre-allocation resource limits checked before constructing core solver buffers.
#derive(Eq, Debug)
pub struct ResourceBudget {
  max_points : Int32
  max_dim : Int32
  max_distance_evals : Int64
}

///|
pub extend ResourceBudget with Eq::{not_equal, equal}

///|
pub extend ResourceBudget with Debug::{to_repr}

///|
/// Returns the default resource budget (`max_points = 50_000`, `max_dim = 4_096`, `max_distance_evals = 2_500_000_000`).
pub fn ResourceBudget::default() -> ResourceBudget {
  { max_points: 50_000, max_dim: 4_096, max_distance_evals: 2_500_000_000L, }
}

///|
/// Constructs and validates a custom `ResourceBudget`.
pub fn ResourceBudget::new(
  max_points~ : Int32 = 50_000,
  max_dim~ : Int32 = 4_096,
  max_distance_evals~ : Int64 = 2_500_000_000L,
) -> ResourceBudget raise HdbscanError {
  if max_points <= 0 {
    raise InvalidParameter("max_points must be positive")
  }
  if max_dim <= 0 {
    raise InvalidParameter("max_dim must be positive")
  }
  if max_distance_evals <= 0L {
    raise InvalidParameter("max_distance_evals must be positive")
  }
  { max_points, max_dim, max_distance_evals, }
}

///|
/// Configuration for HDBSCAN fitting.
#derive(Eq, Debug)
pub struct Config {
  min_cluster_size : Int32
  min_samples : Int32?
  metric : Metric
  alpha : Double
  selection_method : SelectionMethod
  cluster_selection_epsilon : Double
  max_cluster_size : Int32?
  allow_single_cluster : Bool
  algorithm : MstAlgorithm
  budget : ResourceBudget
}

///|
pub extend Config with Eq::{not_equal, equal}

///|
pub extend Config with Debug::{to_repr}

///|
/// Returns the default HDBSCAN configuration (`min_cluster_size = 5`, `metric = Euclidean`, `selection_method = Eom`).
pub fn Config::default() -> Config {
  {
    min_cluster_size: 5,
    min_samples: None,
    metric: Euclidean,
    alpha: 1.0,
    selection_method: Eom,
    cluster_selection_epsilon: 0.0,
    max_cluster_size: None,
    allow_single_cluster: false,
    algorithm: Auto,
    budget: ResourceBudget::default(),
  }
}

///|
/// Constructs and validates an HDBSCAN configuration.
pub fn Config::new(
  min_cluster_size~ : Int32 = 5,
  min_samples~ : Int32? = None,
  metric~ : Metric = Euclidean,
  alpha~ : Double = 1.0,
  selection_method~ : SelectionMethod = Eom,
  cluster_selection_epsilon~ : Double = 0.0,
  max_cluster_size~ : Int32? = None,
  allow_single_cluster~ : Bool = false,
  algorithm~ : MstAlgorithm = Auto,
  budget~ : ResourceBudget = ResourceBudget::default(),
) -> Config raise HdbscanError {
  let cfg : Config = {
    min_cluster_size,
    min_samples,
    metric,
    alpha,
    selection_method,
    cluster_selection_epsilon,
    max_cluster_size,
    allow_single_cluster,
    algorithm,
    budget,
  }
  validate_config(cfg)
  cfg
}

///|
/// Returns the effective `min_samples` value (`min_samples` if specified, otherwise `min_cluster_size`).
pub fn Config::effective_min_samples(self : Config) -> Int32 {
  match self.min_samples {
    Some(k) => k
    None => self.min_cluster_size
  }
}

///|
/// Validates a `Config` instance.
fn validate_config(cfg : Config) -> Unit raise HdbscanError {
  if cfg.min_cluster_size < 2 {
    raise InvalidParameter("min_cluster_size must be at least 2")
  }
  let eff_ms = cfg.effective_min_samples()
  if eff_ms < 1 {
    raise InvalidParameter("min_samples must be at least 1")
  }
  if cfg.alpha.is_nan() || cfg.alpha.is_inf() || cfg.alpha <= 0.0 {
    raise InvalidParameter("alpha must be finite and strictly positive")
  }
  if cfg.cluster_selection_epsilon.is_nan() ||
    cfg.cluster_selection_epsilon.is_inf() ||
    cfg.cluster_selection_epsilon < 0.0 {
    raise InvalidParameter(
      "cluster_selection_epsilon must be finite and non-negative",
    )
  }
  match cfg.max_cluster_size {
    Some(mcs) =>
      if mcs < cfg.min_cluster_size {
        raise InvalidParameter(
          "max_cluster_size must be greater than or equal to min_cluster_size",
        )
      }
    None => ()
  }
  match cfg.metric {
    Minkowski(p) =>
      if p.is_nan() || p.is_inf() || p < 1.0 {
        raise InvalidParameter("Minkowski exponent p must be finite and >= 1.0")
      }
    _ => ()
  }
  if cfg.budget.max_points <= 0 ||
    cfg.budget.max_dim <= 0 ||
    cfg.budget.max_distance_evals <= 0L {
    raise InvalidParameter("resource budget limits must be positive")
  }
}

///|
/// An undirected edge in the mutual reachability minimum spanning tree.
#derive(Eq, Debug)
pub struct MstEdge {
  u : Int32
  v : Int32
  weight : Double
}

///|
pub extend MstEdge with Eq::{not_equal, equal}

///|
pub extend MstEdge with Debug::{to_repr}

///|
/// A single merge step in the single-linkage hierarchy (`0..N-1` are leaves, `N..2N-2` are merged nodes).
#derive(Eq, Debug)
pub struct LinkageStep {
  left : Int32
  right : Int32
  distance : Double
  size : Int32
}

///|
pub extend LinkageStep with Eq::{not_equal, equal}

///|
pub extend LinkageStep with Debug::{to_repr}

///|
/// An edge in the condensed cluster tree (`parent` is a cluster ID >= N; `child` < N is a point, >= N is a child cluster).
#derive(Eq, Debug)
pub struct CondensedEntry {
  parent : Int32
  child : Int32
  lambda_val : Double
  child_size : Int32
}

///|
pub extend CondensedEntry with Eq::{not_equal, equal}

///|
pub extend CondensedEntry with Debug::{to_repr}

///|
/// Out-of-sample approximate cluster prediction for a single unseen query point.
#derive(Eq, Debug)
pub struct Prediction {
  label : Int32
  probability : Double
  attach_distance : Double
}

///|
pub extend Prediction with Eq::{not_equal, equal}

///|
pub extend Prediction with Debug::{to_repr}

///|
/// Density-Based Clustering Validation (DBCV, Moulavi et al. 2014) evaluation report.
#derive(Eq, Debug)
pub struct DbcvReport {
  defined : Bool
  score : Double
  valid_clusters : Int32
  noise_count : Int32
  cluster_labels : Array[Int32]
  cluster_validity : Array[Double]
  dsc : Array[Double]
  dspc_min : Array[Double]
}

///|
pub extend DbcvReport with Eq::{not_equal, equal}

///|
pub extend DbcvReport with Debug::{to_repr}

///|
/// Immutable fitted HDBSCAN clustering model with inspectable hierarchy artifacts.
struct ClusterModel {
  n_points : Int32
  n_features : Int32
  n_clusters : Int32
  config : Config
  algorithm_used : MstAlgorithm
  precomputed : Bool
  labels : Array[Int32]
  probabilities : Array[Double]
  outlier_scores : Array[Double]
  core_distances : Array[Double]
  cluster_persistence : Array[Double]
  mst_edges : Array[MstEdge]
  single_linkage : Array[LinkageStep]
  condensed_tree : Array[CondensedEntry]
  selected_cluster_ids : Array[Int32]
  selected_birth_lambdas : Array[Double]
  selected_max_lambdas : Array[Double]
  centroids : Array[Array[Double]]
  medoids : Array[Int32]
  distance_evals : Int64
  training_points : Array[Array[Double]]
  pred_tree : KdTree?
  pred_node_core_min : Array[Double]
}

///|
pub fn ClusterModel::n_points(self : ClusterModel) -> Int32 {
  self.n_points
}

///|
pub fn ClusterModel::n_features(self : ClusterModel) -> Int32 {
  self.n_features
}

///|
pub fn ClusterModel::n_clusters(self : ClusterModel) -> Int32 {
  self.n_clusters
}

///|
pub fn ClusterModel::config(self : ClusterModel) -> Config {
  self.config
}

///|
pub fn ClusterModel::algorithm_used(self : ClusterModel) -> MstAlgorithm {
  self.algorithm_used
}

///|
pub fn ClusterModel::is_precomputed(self : ClusterModel) -> Bool {
  self.precomputed
}

///|
pub fn ClusterModel::distance_evals(self : ClusterModel) -> Int64 {
  self.distance_evals
}

///|
pub fn ClusterModel::labels(self : ClusterModel) -> Array[Int32] {
  self.labels.copy()
}

///|
pub fn ClusterModel::probabilities(self : ClusterModel) -> Array[Double] {
  self.probabilities.copy()
}

///|
pub fn ClusterModel::outlier_scores(self : ClusterModel) -> Array[Double] {
  self.outlier_scores.copy()
}

///|
pub fn ClusterModel::core_distances(self : ClusterModel) -> Array[Double] {
  self.core_distances.copy()
}

///|
pub fn ClusterModel::cluster_persistence(self : ClusterModel) -> Array[Double] {
  self.cluster_persistence.copy()
}

///|
pub fn ClusterModel::mst_edges(self : ClusterModel) -> Array[MstEdge] {
  self.mst_edges.copy()
}

///|
pub fn ClusterModel::mst_total_weight(self : ClusterModel) -> Double {
  let mut total = 0.0
  for edge in self.mst_edges {
    total += edge.weight
  }
  total
}

///|
pub fn ClusterModel::single_linkage(self : ClusterModel) -> Array[LinkageStep] {
  self.single_linkage.copy()
}

///|
pub fn ClusterModel::condensed_tree(
  self : ClusterModel,
) -> Array[CondensedEntry] {
  self.condensed_tree.copy()
}

///|
pub fn ClusterModel::selected_cluster_ids(self : ClusterModel) -> Array[Int32] {
  self.selected_cluster_ids.copy()
}

///|
pub fn ClusterModel::centroids(self : ClusterModel) -> Array[Array[Double]] {
  let out : Array[Array[Double]] = Array(capacity=self.centroids.length())
  for c in self.centroids {
    out.push(c.copy())
  }
  out
}

///|
pub fn ClusterModel::medoids(self : ClusterModel) -> Array[Int32] {
  self.medoids.copy()
}
