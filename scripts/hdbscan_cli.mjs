#!/usr/bin/env node
/**
 * Thin file-I/O CLI host for Dou292/moon_hdbscan.
 * All parsing (JSON / CSV), standardization, HDBSCAN, GLOSH, predict, and DBCV
 * computation are executed by the compiled MoonBit `Dou292/moon_hdbscan/io` module.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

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
      "       [--min-cluster-size N] [--min-samples K] [--metric NAME] [--selection eom|leaf]",
      "       [--algorithm auto|prim|kdtree_boruvka] [--eps E] [--out <report.json>] [--force]",
    ].join("\n"),
  );
}

function parseArgs(argv) {
  const opts = {
    mode: null,
    input: null,
    out: null,
    force: false,
    columns: null,
    standardize: false,
    min_cluster_size: 5,
    min_samples: null,
    metric: "euclidean",
    selection_method: "eom",
    algorithm: "auto",
    cluster_selection_epsilon: 0.0,
    allow_single_cluster: false,
    include_dbcv: true,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--help" || arg === "-h") {
      printUsage();
      process.exit(0);
    } else if (arg === "--json") {
      opts.mode = "json";
      opts.input = argv[++i];
    } else if (arg === "--csv") {
      opts.mode = "csv";
      opts.input = argv[++i];
    } else if (arg === "--out" || arg === "-o") {
      opts.out = argv[++i];
    } else if (arg === "--force") {
      opts.force = true;
    } else if (arg === "--columns") {
      const raw = argv[++i] ?? "";
      opts.columns = raw.split(",").map((s) => s.trim()).filter(Boolean);
    } else if (arg === "--standardize") {
      opts.standardize = true;
    } else if (arg === "--min-cluster-size") {
      opts.min_cluster_size = Number(argv[++i]);
    } else if (arg === "--min-samples") {
      opts.min_samples = Number(argv[++i]);
    } else if (arg === "--metric") {
      opts.metric = argv[++i];
    } else if (arg === "--selection") {
      opts.selection_method = argv[++i];
    } else if (arg === "--algorithm") {
      opts.algorithm = argv[++i];
    } else if (arg === "--eps") {
      opts.cluster_selection_epsilon = Number(argv[++i]);
    } else if (arg === "--allow-single-cluster") {
      opts.allow_single_cluster = true;
    } else if (arg === "--no-dbcv") {
      opts.include_dbcv = false;
    } else {
      console.error(`Unknown argument: ${arg}`);
      printUsage();
      process.exit(2);
    }
  }
  if (!opts.mode || !opts.input) {
    printUsage();
    process.exit(2);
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
    standardize: opts.standardize,
    min_cluster_size: opts.min_cluster_size,
    min_samples: opts.min_samples,
    metric: opts.metric,
    selection_method: opts.selection_method,
    algorithm: opts.algorithm,
    cluster_selection_epsilon: opts.cluster_selection_epsilon,
    allow_single_cluster: opts.allow_single_cluster,
    include_dbcv: opts.include_dbcv,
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
