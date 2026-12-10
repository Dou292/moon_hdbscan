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
