#!/usr/bin/env node
/**
 * Thin file-I/O CLI host for Dou292/moon_hdbscan.
 * All parsing (JSON / CSV), standardization, HDBSCAN, GLOSH, predict, and DBCV
 * computation are executed by the compiled MoonBit `Dou292/moon_hdbscan/io` module.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const MAX_INPUT_BYTES = 32 * 1024 * 1024;
const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const releaseJs = path.join(repoRoot, "_build", "js", "release", "build", "io", "io.js");
const debugJs = path.join(repoRoot, "_build", "js", "debug", "build", "io", "io.js");
const targetJs = fs.existsSync(releaseJs) ? releaseJs : debugJs;

function printUsage() {
  console.error(
    [
      "Usage:",
      "  node scripts/hdbscan_cli.mjs --json <job.json> [--out <report.json>] [--force]",
      "  node scripts/hdbscan_cli.mjs --csv <data.csv> [--columns c1,c2,...] [--standardize]",
      "       [--no-header] [--strict-missing] [--min-cluster-size N] [--min-samples K]",
      "       [--max-cluster-size M] [--metric NAME] [--p P] [--alpha A]",
      "       [--selection eom|leaf] [--algorithm auto|prim|kdtree_boruvka] [--eps E]",
      "       [--allow-single-cluster] [--max-points N] [--include-centroids] [--no-dbcv]",
      "       [--out <report.json>] [--force]",
      "",
      "Exit codes:",
      "  0  Success",
      "  1  Input validation, budget, or algorithm error (no output file written)",
      "  2  CLI usage error, missing/non-regular input file, or missing JS build",
      "  3  Output file already exists and --force was not provided",
    ].join("\n"),
  );
}

function failUsage(message) {
  console.error(`Error: ${message}`);
  printUsage();
  process.exit(2);
}

function requireValue(argv, index, flag) {
  if (index + 1 >= argv.length) {
    failUsage(`Missing value for ${flag}`);
  }
  return argv[index + 1];
}

function parseStrictInt(raw, flag) {
  if (!/^[+-]?\d+$/.test(raw.trim())) {
    failUsage(`Expected integer for ${flag}, got '${raw}'`);
  }
  const val = Number(raw);
  if (!Number.isSafeInteger(val) || val < -2147483648 || val > 2147483647) {
    failUsage(`Integer out of range for ${flag}: '${raw}'`);
  }
  return val;
}

function parseStrictFinite(raw, flag) {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    failUsage(`Expected finite number for ${flag}, got empty string`);
  }
  const val = Number(trimmed);
  if (!Number.isFinite(val)) {
    failUsage(`Expected finite number for ${flag}, got '${raw}'`);
  }
  return val;
}

function parseArgs(argv) {
  const opts = {
    mode: null,
    input: null,
    out: null,
    force: false,
    columns: null,
    has_header: true,
    skip_missing: true,
    standardize: false,
    min_cluster_size: 5,
    min_samples: null,
    max_cluster_size: null,
    metric: "euclidean",
    p: null,
    alpha: 1.0,
    selection_method: "eom",
    algorithm: "auto",
    cluster_selection_epsilon: 0.0,
    allow_single_cluster: false,
    max_points: null,
    include_centroids: false,
    include_dbcv: true,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--help" || arg === "-h") {
      printUsage();
      process.exit(0);
    } else if (arg === "--json") {
      if (opts.mode !== null) {
        failUsage("Specify only one of --json or --csv");
      }
      opts.mode = "json";
      opts.input = requireValue(argv, i, arg);
      i += 1;
    } else if (arg === "--csv") {
      if (opts.mode !== null) {
        failUsage("Specify only one of --json or --csv");
      }
      opts.mode = "csv";
      opts.input = requireValue(argv, i, arg);
      i += 1;
    } else if (arg === "--out" || arg === "-o") {
      opts.out = requireValue(argv, i, arg);
      i += 1;
    } else if (arg === "--force") {
      opts.force = true;
    } else if (arg === "--columns") {
      const raw = requireValue(argv, i, arg);
      i += 1;
      opts.columns = raw
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
    } else if (arg === "--no-header") {
      opts.has_header = false;
    } else if (arg === "--strict-missing") {
      opts.skip_missing = false;
    } else if (arg === "--standardize") {
      opts.standardize = true;
    } else if (arg === "--min-cluster-size") {
      opts.min_cluster_size = parseStrictInt(requireValue(argv, i, arg), arg);
      i += 1;
    } else if (arg === "--min-samples") {
      opts.min_samples = parseStrictInt(requireValue(argv, i, arg), arg);
      i += 1;
    } else if (arg === "--max-cluster-size") {
      opts.max_cluster_size = parseStrictInt(requireValue(argv, i, arg), arg);
      i += 1;
    } else if (arg === "--metric") {
      opts.metric = requireValue(argv, i, arg);
      i += 1;
    } else if (arg === "--p") {
      opts.p = parseStrictFinite(requireValue(argv, i, arg), arg);
      i += 1;
    } else if (arg === "--alpha") {
      opts.alpha = parseStrictFinite(requireValue(argv, i, arg), arg);
      i += 1;
    } else if (arg === "--selection") {
      opts.selection_method = requireValue(argv, i, arg);
      i += 1;
    } else if (arg === "--algorithm") {
      opts.algorithm = requireValue(argv, i, arg);
      i += 1;
    } else if (arg === "--eps") {
      opts.cluster_selection_epsilon = parseStrictFinite(requireValue(argv, i, arg), arg);
      i += 1;
    } else if (arg === "--allow-single-cluster") {
      opts.allow_single_cluster = true;
    } else if (arg === "--max-points") {
      opts.max_points = parseStrictInt(requireValue(argv, i, arg), arg);
      i += 1;
    } else if (arg === "--include-centroids") {
      opts.include_centroids = true;
    } else if (arg === "--no-dbcv") {
      opts.include_dbcv = false;
    } else {
      failUsage(`Unknown argument: ${arg}`);
    }
  }
  if (!opts.mode || !opts.input) {
    failUsage("One of --json or --csv is required");
  }
  return opts;
}

if (!fs.existsSync(targetJs)) {
  console.error("Compiled MoonBit JS module not found. Run `moon build --target js` first.");
  process.exit(2);
}

const opts = parseArgs(process.argv.slice(2));
const inputPath = path.resolve(opts.input);
if (!fs.existsSync(inputPath)) {
  console.error(`Input file not found: ${inputPath}`);
  process.exit(2);
}

const stat = fs.statSync(inputPath);
if (!stat.isFile()) {
  console.error(`Input path is not a regular file: ${inputPath}`);
  process.exit(2);
}
if (stat.size > MAX_INPUT_BYTES) {
  console.error(`[BudgetExceeded] Input file size (${stat.size} bytes) exceeds 32 MiB size guard`);
  process.exit(1);
}

if (opts.out) {
  const outPath = path.resolve(opts.out);
  if (fs.existsSync(outPath) && !opts.force) {
    console.error(`Refusing to overwrite existing output file without --force: ${outPath}`);
    process.exit(3);
  }
}

const { run_json_job, run_csv_job } = await import(pathToFileURL(targetJs).href);
const rawInput = fs.readFileSync(inputPath, "utf8");

let resultStr;
if (opts.mode === "json") {
  resultStr = run_json_job(rawInput);
} else {
  const csvOpts = {
    columns: opts.columns,
    has_header: opts.has_header,
    skip_missing: opts.skip_missing,
    standardize: opts.standardize,
    min_cluster_size: opts.min_cluster_size,
    min_samples: opts.min_samples,
    max_cluster_size: opts.max_cluster_size,
    metric: opts.metric,
    p: opts.p,
    alpha: opts.alpha,
    selection_method: opts.selection_method,
    algorithm: opts.algorithm,
    cluster_selection_epsilon: opts.cluster_selection_epsilon,
    allow_single_cluster: opts.allow_single_cluster,
    include_centroids: opts.include_centroids,
    include_dbcv: opts.include_dbcv,
    budget: opts.max_points !== null ? { max_points: opts.max_points } : null,
  };
  resultStr = run_csv_job(rawInput, JSON.stringify(csvOpts));
}

const parsed = JSON.parse(resultStr);
if (!parsed.ok) {
  console.error(`[${parsed.error_kind}] ${parsed.message}`);
  process.exit(1);
}

if (opts.out) {
  const outPath = path.resolve(opts.out);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  const flag = opts.force ? "w" : "wx";
  fs.writeFileSync(outPath, JSON.stringify(parsed, null, 2) + "\n", { encoding: "utf8", flag });
} else {
  process.stdout.write(JSON.stringify(parsed, null, 2) + "\n");
}
