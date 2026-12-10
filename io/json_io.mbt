///|
/// Decodes a JSON array of numbers into `Array[Double]`.
fn decode_double_row(val : Json, ctx : String) -> Array[Double] raise {
  match val {
    Array(items) => {
      let row : Array[Double] = Array(capacity=items.length())
      for item in items {
        match item {
          Number(x, ..) => row.push(x)
          _ => fail("expected numeric value in \{ctx}")
        }
      }
      row
    }
    _ => fail("expected array in \{ctx}")
  }
}

///|
/// Decodes a 2D JSON array of numbers into `Array[Array[Double]]`.
fn decode_matrix(val : Json, ctx : String) -> Array[Array[Double]] raise {
  match val {
    Array(rows) => {
      let mat : Array[Array[Double]] = Array(capacity=rows.length())
      for i = 0; i < rows.length(); i = i + 1 {
        mat.push(decode_double_row(rows[i], "\{ctx}[\{i}]"))
      }
      mat
    }
    _ => fail("expected 2D array in \{ctx}")
  }
}

///|
fn get_opt_int(
  obj : Map[String, Json],
  key : String,
  default_val : Int,
) -> Int raise {
  match obj.get(key) {
    None | Some(Null) => default_val
    Some(Number(x, ..)) => x.to_int()
    _ => fail("expected integer for '\{key}'")
  }
}

///|
fn get_opt_int_opt(obj : Map[String, Json], key : String) -> Int? raise {
  match obj.get(key) {
    None | Some(Null) => None
    Some(Number(x, ..)) => Some(x.to_int())
    _ => fail("expected integer or null for '\{key}'")
  }
}

///|
fn get_opt_double(
  obj : Map[String, Json],
  key : String,
  default_val : Double,
) -> Double raise {
  match obj.get(key) {
    None | Some(Null) => default_val
    Some(Number(x, ..)) => x
    _ => fail("expected number for '\{key}'")
  }
}

///|
fn get_opt_bool(
  obj : Map[String, Json],
  key : String,
  default_val : Bool,
) -> Bool raise {
  match obj.get(key) {
    None | Some(Null) => default_val
    Some(True) => true
    Some(False) => false
    _ => fail("expected boolean for '\{key}'")
  }
}

///|
fn parse_metric(obj : Map[String, Json]) -> @moon_hdbscan.Metric raise {
  match obj.get("metric") {
    None | Some(Null) => @moon_hdbscan.Euclidean
    Some(String("euclidean")) => @moon_hdbscan.Euclidean
    Some(String("squared_euclidean")) => @moon_hdbscan.SquaredEuclidean
    Some(String("manhattan")) | Some(String("l1")) => @moon_hdbscan.Manhattan
    Some(String("chebyshev")) | Some(String("linf")) => @moon_hdbscan.Chebyshev
    Some(String("cosine")) => @moon_hdbscan.Cosine
    Some(String("minkowski")) => {
      let p = get_opt_double(obj, "p", 2.0)
      @moon_hdbscan.Minkowski(p)
    }
    Some(String(other)) => fail("unsupported metric '\{other}'")
    _ => fail("expected string for 'metric'")
  }
}

///|
fn parse_selection(
  obj : Map[String, Json],
) -> @moon_hdbscan.SelectionMethod raise {
  match obj.get("selection_method") {
    None | Some(Null) | Some(String("eom")) => @moon_hdbscan.Eom
    Some(String("leaf")) => @moon_hdbscan.Leaf
    Some(String(other)) => fail("unsupported selection_method '\{other}'")
    _ => fail("expected string for 'selection_method'")
  }
}

///|
fn parse_algorithm(obj : Map[String, Json]) -> @moon_hdbscan.MstAlgorithm raise {
  match obj.get("algorithm") {
    None | Some(Null) | Some(String("auto")) => @moon_hdbscan.Auto
    Some(String("prim")) => @moon_hdbscan.Prim
    Some(String("kdtree_boruvka")) => @moon_hdbscan.KdTreeBoruvka
    Some(String(other)) => fail("unsupported algorithm '\{other}'")
    _ => fail("expected string for 'algorithm'")
  }
}

///|
fn algorithm_name(alg : @moon_hdbscan.MstAlgorithm) -> String {
  match alg {
    @moon_hdbscan.Auto => "auto"
    @moon_hdbscan.Prim => "prim"
    @moon_hdbscan.KdTreeBoruvka => "kdtree_boruvka"
  }
}

///|
fn ints_to_json(xs : Array[Int]) -> Json {
  Json::array(xs.map(fn(x) { Json::number(x.to_double()) }))
}

///|
fn doubles_to_json(xs : Array[Double]) -> Json {
  Json::array(
    xs.map(fn(x) {
      if x.is_nan() || x.is_inf() {
        Json::null()
      } else {
        Json::number(x)
      }
    }),
  )
}

///|
fn mst_edges_to_json(edges : Array[@moon_hdbscan.MstEdge]) -> Json {
  Json::array(
    edges.map(fn(e) {
      Json::array([
        Json::number(e.u.to_double()),
        Json::number(e.v.to_double()),
        Json::number(e.weight),
      ])
    }),
  )
}

///|
fn error_json(kind : String, message : String) -> String {
  Json::object({
    "ok": Json::boolean(false),
    "error_kind": Json::string(kind),
    "message": Json::string(message),
  }).stringify()
}

///|
/// Executes a JSON-encoded HDBSCAN clustering job and returns a JSON result string.
/// Works identically across native, JS, and wasm-gc targets with zero host I/O dependencies.
pub fn run_json_job(input : String) -> String {
  if input.length() > 32 * 1024 * 1024 {
    return error_json("BudgetExceeded", "JSON input exceeds 32 MiB size guard")
  }
  let parsed = @json.parse(input) catch {
    err => return error_json("ParseError", err.to_string())
  }
  let obj = match parsed {
    Object(m) => m
    _ => return error_json("InvalidInput", "root JSON value must be an object")
  }
  try {
    let min_cluster_size = get_opt_int(obj, "min_cluster_size", 5)
    let min_samples = get_opt_int_opt(obj, "min_samples")
    let metric = parse_metric(obj)
    let alpha = get_opt_double(obj, "alpha", 1.0)
    let selection_method = parse_selection(obj)
    let algorithm = parse_algorithm(obj)
    let eps = get_opt_double(obj, "cluster_selection_epsilon", 0.0)
    let max_cluster_size = get_opt_int_opt(obj, "max_cluster_size")
    let allow_single_cluster = get_opt_bool(obj, "allow_single_cluster", false)
    let include_mst = get_opt_bool(obj, "include_mst", false)
    let include_condensed = get_opt_bool(obj, "include_condensed", false)
    let include_dbcv = get_opt_bool(obj, "include_dbcv", false)
    let cfg = @moon_hdbscan.Config::new(
      min_cluster_size~,
      min_samples~,
      metric~,
      alpha~,
      selection_method~,
      cluster_selection_epsilon=eps,
      max_cluster_size~,
      allow_single_cluster~,
      algorithm~,
    )
    let model = match obj.get("distance_matrix") {
      Some(mat_json) => {
        let mat = decode_matrix(mat_json, "distance_matrix")
        @moon_hdbscan.fit_precomputed(mat, config=cfg)
      }
      None =>
        match obj.get("points") {
          Some(pts_json) => {
            let pts = decode_matrix(pts_json, "points")
            @moon_hdbscan.fit(pts, config=cfg)
          }
          None =>
            fail("JSON job must provide either 'points' or 'distance_matrix'")
        }
    }
    let out : Map[String, Json] = {
      "ok": Json::boolean(true),
      "n_points": Json::number(model.n_points().to_double()),
      "n_features": Json::number(model.n_features().to_double()),
      "n_clusters": Json::number(model.n_clusters().to_double()),
      "algorithm_used": Json::string(algorithm_name(model.algorithm_used())),
      "labels": ints_to_json(model.labels()),
      "probabilities": doubles_to_json(model.probabilities()),
      "outlier_scores": doubles_to_json(model.outlier_scores()),
      "core_distances": doubles_to_json(model.core_distances()),
      "cluster_persistence": doubles_to_json(model.cluster_persistence()),
      "medoids": ints_to_json(model.medoids()),
      "mst_total_weight": Json::number(model.mst_total_weight()),
      "distance_evals": Json::number(model.distance_evals().to_double()),
    }
    if include_mst {
      out["mst_edges"] = mst_edges_to_json(model.mst_edges())
    }
    if include_condensed {
      out["condensed_tree"] = Json::array(
        model
        .condensed_tree()
        .map(fn(e) {
          Json::array([
            Json::number(e.parent.to_double()),
            Json::number(e.child.to_double()),
            if e.lambda_val.is_inf() {
              Json::null()
            } else {
              Json::number(e.lambda_val)
            },
            Json::number(e.child_size.to_double()),
          ])
        }),
      )
    }
    if include_dbcv && !model.is_precomputed() {
      let rep = model.dbcv()
      out["dbcv"] = Json::object({
        "defined": Json::boolean(rep.defined),
        "score": Json::number(rep.score),
        "valid_clusters": Json::number(rep.valid_clusters.to_double()),
        "noise_count": Json::number(rep.noise_count.to_double()),
        "cluster_validity": doubles_to_json(rep.cluster_validity),
        "dsc": doubles_to_json(rep.dsc),
        "dspc_min": doubles_to_json(rep.dspc_min),
      })
    }
    match obj.get("predict_points") {
      Some(q_json) => {
        let q_pts = decode_matrix(q_json, "predict_points")
        let preds = model.predict_batch(q_pts)
        out["predictions"] = Json::array(
          preds.map(fn(pr) {
            Json::object({
              "label": Json::number(pr.label.to_double()),
              "probability": Json::number(pr.probability),
              "attach_distance": if pr.attach_distance.is_inf() {
                Json::null()
              } else {
                Json::number(pr.attach_distance)
              },
            })
          }),
        )
      }
      None => ()
    }
    Json::object(out).stringify()
  } catch {
    @moon_hdbscan.EmptyInput(m) => error_json("EmptyInput", m)
    @moon_hdbscan.DimensionMismatch(m) => error_json("DimensionMismatch", m)
    @moon_hdbscan.NonFiniteValue(m) => error_json("NonFiniteValue", m)
    @moon_hdbscan.InvalidParameter(m) => error_json("InvalidParameter", m)
    @moon_hdbscan.InvalidDistanceMatrix(m) =>
      error_json("InvalidDistanceMatrix", m)
    @moon_hdbscan.BudgetExceeded(m) => error_json("BudgetExceeded", m)
    @moon_hdbscan.ModelMismatch(m) => error_json("ModelMismatch", m)
    err => error_json("InvalidInput", err.to_string())
  }
}
