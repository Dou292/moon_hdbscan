///|
/// Pure MoonBit CSV numeric table parser with optional Z-score standardization and missing-row skipping.
/// Keeps all data parsing and numeric preprocessing portable across native, JS, and wasm-gc.

///|
/// Result of parsing a CSV feature table.
pub struct CsvParseResult {
  points : Array[Array[Double]]
  kept_rows : Int32
  skipped_rows : Int32
  columns : Array[String]
}

///|
/// Splits one CSV line supporting RFC 4180 quoted fields and `""` escaped quotes.
/// Rejects unterminated quoted fields instead of silently accepting malformed input.
fn split_csv_line(line : String, line_no : Int32) -> Array[String] raise {
  let fields : Array[String] = []
  let sb = StringBuilder()
  let chars = line.to_array()
  let len = chars.length()
  let mut in_quotes = false
  let mut i = 0
  while i < len {
    let ch = chars[i]
    if in_quotes {
      if ch == '"' {
        if i + 1 < len && chars[i + 1] == '"' {
          sb.write_char('"')
          i += 2
        } else {
          in_quotes = false
          i += 1
        }
      } else if ch != '\r' {
        sb.write_char(ch)
        i += 1
      } else {
        i += 1
      }
    } else if ch == '"' {
      in_quotes = true
      i += 1
    } else if ch == ',' {
      fields.push(sb.to_string().trim().to_owned())
      sb.reset()
      i += 1
    } else if ch != '\r' {
      sb.write_char(ch)
      i += 1
    } else {
      i += 1
    }
  }
  if in_quotes {
    fail("unterminated quoted field at CSV line \{line_no}")
  }
  fields.push(sb.to_string().trim().to_owned())
  fields
}

///|
fn is_missing_cell(cell : String) -> Bool {
  cell.length() == 0 || cell == "NA" || cell == "NaN"
}

///|
/// Parses a CSV string into dense numeric feature vectors by selecting column indices or header names.
/// Strips a leading UTF-8 BOM if present, supports RFC 4180 escaped quotes (`""`), and skips missing
/// rows when `skip_missing` is true. When `selected_columns` is empty, each column is inspected at its
/// first non-missing data cell so a blank entry in row 1 does not silently drop a numeric column.
pub fn parse_csv_features(
  csv_text : String,
  selected_columns~ : Array[String] = [],
  has_header~ : Bool = true,
  skip_missing~ : Bool = true,
  standardize~ : Bool = false,
) -> CsvParseResult raise {
  if csv_text.length() > 32 * 1024 * 1024 {
    fail("CSV input exceeds 32 MiB size guard")
  }
  let cleaned_csv = match csv_text.strip_prefix("\u{FEFF}") {
    Some(rest) => rest.to_owned()
    None => csv_text
  }
  let raw_lines : Array[String] = []
  let line_numbers : Array[Int32] = []
  let mut src_line = 0
  for part in cleaned_csv.split("\n") {
    src_line += 1
    let trimmed = part.trim().to_owned()
    if trimmed.length() > 0 {
      raw_lines.push(trimmed)
      line_numbers.push(src_line)
    }
  }
  if raw_lines.is_empty() {
    fail("CSV input is empty")
  }

  let parsed_rows : Array[Array[String]] = Array(capacity=raw_lines.length())
  for i = 0; i < raw_lines.length(); i = i + 1 {
    parsed_rows.push(split_csv_line(raw_lines[i], line_numbers[i]))
  }

  let mut start_row = 0
  let header : Array[String] = if has_header {
    start_row = 1
    parsed_rows[0]
  } else {
    Array::makei(parsed_rows[0].length(), fn(i) { "col_\{i}" })
  }
  if start_row >= parsed_rows.length() {
    fail("CSV contains no data rows")
  }

  let col_indices : Array[Int32] = []
  let col_names : Array[String] = []
  if !selected_columns.is_empty() {
    for want in selected_columns {
      let mut found = -1
      for j = 0; j < header.length(); j = j + 1 {
        if header[j] == want {
          found = j
          break
        }
      }
      if found < 0 {
        let idx = @string.parse_int(want) catch {
          _ => fail("column '\{want}' not found in CSV header")
        }
        if idx >= 0 && idx < header.length() {
          found = idx
        } else {
          fail("column '\{want}' not found in CSV header")
        }
      }
      col_indices.push(found)
      col_names.push(header[found])
    }
  } else {
    let mut max_cols = header.length()
    for r = start_row; r < parsed_rows.length(); r = r + 1 {
      if parsed_rows[r].length() > max_cols {
        max_cols = parsed_rows[r].length()
      }
    }
    for j = 0; j < max_cols; j = j + 1 {
      let mut probe_cell : String? = None
      for r = start_row; r < parsed_rows.length(); r = r + 1 {
        if j < parsed_rows[r].length() && !is_missing_cell(parsed_rows[r][j]) {
          probe_cell = Some(parsed_rows[r][j])
          break
        }
      }
      match probe_cell {
        Some(cell) =>
          try {
            let v = @string.parse_double(cell)
            if !v.is_nan() && !v.is_inf() {
              col_indices.push(j)
              col_names.push(
                if j < header.length() {
                  header[j]
                } else {
                  "col_\{j}"
                },
              )
            }
          } catch {
            _ => ()
          }
        None => ()
      }
    }
  }
  if col_indices.is_empty() {
    fail("no numeric columns selected or detected in CSV")
  }

  let points : Array[Array[Double]] = []
  let mut skipped = 0
  for r = start_row; r < parsed_rows.length(); r = r + 1 {
    let fields = parsed_rows[r]
    let row : Array[Double] = Array(capacity=col_indices.length())
    let mut missing = false
    for idx in col_indices {
      if idx >= fields.length() || is_missing_cell(fields[idx]) {
        missing = true
        break
      }
      let v = @string.parse_double(fields[idx]) catch {
        _ =>
          fail(
            "invalid numeric value '\{fields[idx]}' at CSV line \{line_numbers[r]}",
          )
      }
      if v.is_nan() || v.is_inf() {
        fail(
          "invalid numeric value '\{fields[idx]}' at CSV line \{line_numbers[r]}",
        )
      }
      row.push(v)
    }
    if missing {
      if skip_missing {
        skipped += 1
        continue
      } else {
        fail("missing value at CSV line \{line_numbers[r]}")
      }
    }
    points.push(row)
  }

  if points.is_empty() {
    fail("no complete numeric rows found in CSV")
  }

  if standardize {
    let n = points.length()
    let d = col_indices.length()
    let n_dbl = n.to_double()
    for j = 0; j < d; j = j + 1 {
      let mut mean = 0.0
      for i = 0; i < n; i = i + 1 {
        mean += points[i][j]
      }
      mean = mean / n_dbl
      let mut variance = 0.0
      for i = 0; i < n; i = i + 1 {
        let diff = points[i][j] - mean
        variance += diff * diff
      }
      let std_dev = (variance / n_dbl).sqrt()
      if std_dev > 0.0 {
        for i = 0; i < n; i = i + 1 {
          points[i][j] = (points[i][j] - mean) / std_dev
        }
      } else {
        for i = 0; i < n; i = i + 1 {
          points[i][j] = 0.0
        }
      }
    }
  }

  {
    points,
    kept_rows: points.length(),
    skipped_rows: skipped,
    columns: col_names,
  }
}

///|
/// Executes an HDBSCAN job directly on a CSV table and a JSON options object string.
#export_name("run_csv_job")
pub fn run_csv_job(csv_text : String, options_json : String) -> String {
  if csv_text.length() > 32 * 1024 * 1024 {
    return error_json("BudgetExceeded", "CSV input exceeds 32 MiB size guard")
  }
  if options_json.length() > 1 * 1024 * 1024 {
    return error_json(
      "BudgetExceeded", "CSV options JSON exceeds 1 MiB size guard",
    )
  }
  let opts = @json.parse(options_json) catch {
    err => return error_json("ParseError", err.to_string())
  }
  let obj = match opts {
    Object(m) => m
    _ => return error_json("InvalidInput", "options must be a JSON object")
  }
  try {
    let cols : Array[String] = match obj.get("columns") {
      None | Some(Null) => []
      Some(Array(arr)) => {
        let out : Array[String] = Array(capacity=arr.length())
        for item in arr {
          match item {
            String(s) => out.push(s)
            _ => fail("columns must be an array of strings")
          }
        }
        out
      }
      _ => fail("columns must be an array of strings")
    }
    let has_header = get_opt_bool(obj, "has_header", true)
    let skip_missing = get_opt_bool(obj, "skip_missing", true)
    let standardize = get_opt_bool(obj, "standardize", false)
    let parsed = parse_csv_features(
      csv_text,
      selected_columns=cols,
      has_header~,
      skip_missing~,
      standardize~,
    )

    let min_cluster_size = get_opt_int(obj, "min_cluster_size", 5)
    let min_samples = get_opt_int_opt(obj, "min_samples")
    let metric = parse_metric(obj)
    let alpha = get_opt_double(obj, "alpha", 1.0)
    let selection_method = parse_selection(obj)
    let algorithm = parse_algorithm(obj)
    let eps = get_opt_double(obj, "cluster_selection_epsilon", 0.0)
    let max_cluster_size = get_opt_int_opt(obj, "max_cluster_size")
    let allow_single_cluster = get_opt_bool(obj, "allow_single_cluster", false)
    let include_dbcv = get_opt_bool(obj, "include_dbcv", true)
    let include_centroids = get_opt_bool(obj, "include_centroids", false)
    let budget = parse_budget(obj)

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
      budget~,
    )
    let model = @moon_hdbscan.fit(parsed.points, config=cfg)
    let out : Map[String, Json] = {
      "ok": Json::boolean(true),
      "kept_rows": Json::number(parsed.kept_rows.to_double()),
      "skipped_rows": Json::number(parsed.skipped_rows.to_double()),
      "columns": Json::array(parsed.columns.map(fn(s) { Json::string(s) })),
      "standardized": Json::boolean(standardize),
      "n_points": Json::number(model.n_points().to_double()),
      "n_features": Json::number(model.n_features().to_double()),
      "n_clusters": Json::number(model.n_clusters().to_double()),
      "algorithm_used": Json::string(algorithm_name(model.algorithm_used())),
      "labels": ints_to_json(model.labels()),
      "probabilities": doubles_to_json(model.probabilities()),
      "outlier_scores": doubles_to_json(model.outlier_scores()),
      "cluster_persistence": doubles_to_json(model.cluster_persistence()),
      "medoids": ints_to_json(model.medoids()),
      "mst_total_weight": finite_or_null(model.mst_total_weight()),
      "distance_evals": Json::number(model.distance_evals().to_double()),
    }
    if include_centroids {
      out["centroids"] = Json::array(model.centroids().map(doubles_to_json))
    }
    if include_dbcv {
      let rep = model.dbcv()
      out["dbcv"] = Json::object({
        "defined": Json::boolean(rep.defined),
        "score": finite_or_null(rep.score),
        "valid_clusters": Json::number(rep.valid_clusters.to_double()),
        "noise_count": Json::number(rep.noise_count.to_double()),
      })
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
