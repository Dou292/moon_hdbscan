import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const releaseJs = path.join(repoRoot, "_build", "js", "release", "build", "io", "io.js");
const debugJs = path.join(repoRoot, "_build", "js", "debug", "build", "io", "io.js");
const targetJs = fs.existsSync(releaseJs) ? releaseJs : debugJs;

if (!fs.existsSync(targetJs)) {
  console.error("Missing compiled JS module. Run `moon build --target js` first.");
  process.exit(2);
}

const { run_json_job } = await import(pathToFileURL(targetJs).href);

const inputArg = process.argv[2];
const raw = inputArg && inputArg !== "-" ? fs.readFileSync(inputArg, "utf8") : fs.readFileSync(0, "utf8");
const out = run_json_job(raw);
process.stdout.write(out + "\n");
