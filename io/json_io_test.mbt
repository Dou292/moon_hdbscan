///|
test "run_json_job executes feature fit and rejects invalid input" {
  let job =
    #|{"min_cluster_size":3,"min_samples":3,"points":[[0,0],[0.1,0],[0,0.1],[0.1,0.1],[5,5],[5.1,5],[5,5.1],[5.1,5.1],[20,20]]}
  let res_str = @io.run_json_job(job)
  let parsed = @json.parse(res_str)
  match parsed {
    Object(m) => {
      assert_eq(m.get("ok"), Some(Json::boolean(true)))
      assert_eq(m.get("n_clusters"), Some(Json::number(2.0)))
    }
    _ => fail("expected JSON object")
  }

  let bad = @io.run_json_job("{\"points\":[]}")
  let bad_parsed = @json.parse(bad)
  match bad_parsed {
    Object(m) => {
      assert_eq(m.get("ok"), Some(Json::boolean(false)))
      assert_eq(m.get("error_kind"), Some(Json::string("EmptyInput")))
    }
    _ => fail("expected error JSON object")
  }
}

///|
test "run_csv_job parses numeric columns, skips missing rows, and standardizes" {
  let csv =
    #|species,x,y
    #|A,0.0,0.0
    #|A,0.1,0.0
    #|A,0.0,0.1
    #|A,0.1,0.1
    #|A,,
    #|B,10.0,10.0
    #|B,10.1,10.0
    #|B,10.0,10.1
    #|B,10.1,10.1
    #|X,50.0,-40.0
  let opts =
    #|{"columns":["x","y"],"min_cluster_size":3,"min_samples":3,"standardize":true,"include_dbcv":true}
  let res_str = @io.run_csv_job(csv, opts)
  let parsed = @json.parse(res_str)
  match parsed {
    Object(m) => {
      assert_eq(m.get("ok"), Some(Json::boolean(true)))
      assert_eq(m.get("kept_rows"), Some(Json::number(9.0)))
      assert_eq(m.get("skipped_rows"), Some(Json::number(1.0)))
      assert_eq(m.get("n_clusters"), Some(Json::number(2.0)))
    }
    _ => fail("expected JSON object")
  }
}

///|
test "run_json_job rejects fractional integers, dual inputs, and respects budget" {
  // Fractional min_cluster_size must not silently truncate to 3.
  match
    @json.parse(
      @io.run_json_job("{\"min_cluster_size\":3.5,\"points\":[[0],[1],[2]]}"),
    ) {
    Object(m) => {
      assert_eq(m.get("ok"), Some(Json::boolean(false)))
      assert_eq(m.get("error_kind"), Some(Json::string("InvalidInput")))
    }
    _ => fail("expected error JSON")
  }

  // Supplying both points and distance_matrix must be rejected.
  match
    @json.parse(
      @io.run_json_job(
        "{\"points\":[[0],[1]],\"distance_matrix\":[[0,1],[1,0]]}",
      ),
    ) {
    Object(m) => {
      assert_eq(m.get("ok"), Some(Json::boolean(false)))
      assert_eq(m.get("error_kind"), Some(Json::string("InvalidInput")))
    }
    _ => fail("expected error JSON")
  }

  // Custom resource budget enforced cleanly.
  match
    @json.parse(
      @io.run_json_job(
        "{\"min_cluster_size\":2,\"budget\":{\"max_points\":2},\"points\":[[0],[1],[2]]}",
      ),
    ) {
    Object(m) => {
      assert_eq(m.get("ok"), Some(Json::boolean(false)))
      assert_eq(m.get("error_kind"), Some(Json::string("BudgetExceeded")))
    }
    _ => fail("expected BudgetExceeded JSON")
  }

  // include_centroids emits centroids when requested.
  match
    @json.parse(
      @io.run_json_job(
        "{\"min_cluster_size\":3,\"min_samples\":3,\"include_centroids\":true,\"points\":[[0,0],[0.1,0],[0,0.1],[0.1,0.1],[5,5],[5.1,5],[5,5.1],[5.1,5.1]]}",
      ),
    ) {
    Object(m) => {
      assert_eq(m.get("ok"), Some(Json::boolean(true)))
      assert_true(m.get("centroids") is Some(Array(_)))
    }
    _ => fail("expected ok JSON with centroids")
  }
}

///|
test "parse_csv_features handles UTF-8 BOM, RFC 4180 quotes, row-1 missing auto-detect, and malformed quotes" {
  // Leading UTF-8 BOM + escaped quotes + missing value in first data row for auto-detected numeric column y.
  let csv = "\u{FEFF}\"name, label\",\"x \"\"mm\"\"\",y\r\n" +
    "\"a,1\",0.0,\r\n" +
    "\"a,2\",0.0,0.0\r\n" +
    "\"a,3\",0.1,0.0\r\n" +
    "\"a,4\",0.0,0.1\r\n"
  let parsed = @io.parse_csv_features(csv)
  assert_eq(parsed.columns, ["x \"mm\"", "y"])
  assert_eq(parsed.kept_rows, 3)
  assert_eq(parsed.skipped_rows, 1)

  // Unterminated quoted field must fail cleanly.
  let mut bad_quote = false
  try {
    let _ = @io.parse_csv_features("a,b\n\"unterminated,1.0\n")
  } catch {
    _ => bad_quote = true
  }
  assert_true(bad_quote)

  // skip_missing=false rejects blank cells both with explicit columns and auto-detected columns.
  let mut strict_err = false
  try {
    let _ = @io.parse_csv_features("x,y\n1.0,\n2.0,3.0\n", skip_missing=false)
  } catch {
    _ => strict_err = true
  }
  assert_true(strict_err)

  let mut strict_explicit_err = false
  try {
    let _ = @io.parse_csv_features(
      "x,y\n1.0,\n",
      selected_columns=["x", "y"],
      skip_missing=false,
    )
  } catch {
    _ => strict_explicit_err = true
  }
  assert_true(strict_explicit_err)

  // run_csv_job enforces custom budget and returns BudgetExceeded.
  let bres = @io.run_csv_job(
    "x,y\n0,0\n1,1\n2,2\n", "{\"min_cluster_size\":2,\"budget\":{\"max_points\":2}}",
  )
  match @json.parse(bres) {
    Object(m) => {
      assert_eq(m.get("ok"), Some(Json::boolean(false)))
      assert_eq(m.get("error_kind"), Some(Json::string("BudgetExceeded")))
    }
    _ => fail("expected BudgetExceeded JSON")
  }
}

///|
test "run_json_job and run_csv_job cover precomputed, optional outputs, all metrics, and error kinds" {
  // Precomputed distance_matrix + include_mst + include_condensed
  let prec_job =
    #|{"min_cluster_size":3,"min_samples":2,"selection_method":"leaf","algorithm":"prim","include_mst":true,"include_condensed":true,"distance_matrix":[[0,0.1,0.1,5,5,5],[0.1,0,0.1,5,5,5],[0.1,0.1,0,5,5,5],[5,5,5,0,0.1,0.1],[5,5,5,0.1,0,0.1],[5,5,5,0.1,0.1,0]]}
  match @json.parse(@io.run_json_job(prec_job)) {
    Object(m) => {
      assert_eq(m.get("ok"), Some(Json::boolean(true)))
      assert_eq(m.get("n_clusters"), Some(Json::number(2.0)))
      assert_true(m.get("mst_edges") is Some(Array(_)))
      assert_true(m.get("condensed_tree") is Some(Array(_)))
    }
    _ => fail("expected ok precomputed JSON")
  }

  // Feature job with include_dbcv + predict_points across all 6 metric strings
  let metrics = [
    "\"euclidean\"", "\"squared_euclidean\"", "\"manhattan\"", "\"chebyshev\"", "\"cosine\"",
    "\"minkowski\",\"p\":3.0",
  ]
  for m_str in metrics {
    let j = "{\"min_cluster_size\":3,\"min_samples\":3,\"metric\":" +
      m_str +
      ",\"include_dbcv\":true,\"points\":[[1,0.1],[1.05,0.1],[1,0.15],[1.05,0.15],[0.1,5],[0.1,5.05],[0.15,5],[0.15,5.05]],\"predict_points\":[[1.02,0.12]]}"
    match @json.parse(@io.run_json_job(j)) {
      Object(obj) => {
        assert_eq(obj.get("ok"), Some(Json::boolean(true)))
        assert_true(obj.get("dbcv") is Some(Object(_)))
        assert_true(obj.get("predictions") is Some(Array(_)))
      }
      _ => fail("expected ok JSON for metric \{m_str}")
    }
  }

  // ParseError, root non-object, unsupported metric/selection/algorithm
  match @json.parse(@io.run_json_job("{broken")) {
    Object(m) =>
      assert_eq(m.get("error_kind"), Some(Json::string("ParseError")))
    _ => fail("expected ParseError")
  }
  match @json.parse(@io.run_json_job("[1,2,3]")) {
    Object(m) =>
      assert_eq(m.get("error_kind"), Some(Json::string("InvalidInput")))
    _ => fail("expected InvalidInput for array root")
  }
  for
    bad_job in [
      "{\"points\":[[0],[1]],\"metric\":\"hamming\"}", "{\"points\":[[0],[1]],\"selection_method\":\"unknown\"}",
      "{\"points\":[[0],[1]],\"algorithm\":\"ball_tree\"}", "{\"points\":[[0],[1]],\"budget\":42}",
      "{}",
    ] {
    match @json.parse(@io.run_json_job(bad_job)) {
      Object(m) => assert_eq(m.get("ok"), Some(Json::boolean(false)))
      _ => fail("expected error JSON for \{bad_job}")
    }
  }

  // CSV without header + constant column z-score standardization (zero std_dev -> 0.0)
  let no_hdr = "0.0,5.0\n0.1,5.0\n0.0,5.0\n0.1,5.0\n8.0,5.0\n8.1,5.0\n8.0,5.0\n8.1,5.0\n"
  let cres = @io.run_csv_job(
    no_hdr, "{\"has_header\":false,\"standardize\":true,\"min_cluster_size\":3,\"min_samples\":3,\"include_centroids\":true}",
  )
  match @json.parse(cres) {
    Object(m) => {
      assert_eq(m.get("ok"), Some(Json::boolean(true)))
      assert_eq(m.get("n_clusters"), Some(Json::number(2.0)))
      assert_true(m.get("centroids") is Some(Array(_)))
    }
    _ => fail("expected ok no-header CSV job")
  }

  // Invalid CSV options JSON -> ParseError
  match @json.parse(@io.run_csv_job("x\n1\n", "{bad")) {
    Object(m) =>
      assert_eq(m.get("error_kind"), Some(Json::string("ParseError")))
    _ => fail("expected ParseError on CSV options")
  }
}
