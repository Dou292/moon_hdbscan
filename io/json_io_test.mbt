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
