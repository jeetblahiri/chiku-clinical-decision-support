// Runs the whole tool inside the browser: Python (Pyodide) for the signals and the decision model,
// ONNX Runtime for the Chiku network. No recording and no answer is sent anywhere.
import { loadPyodide } from "./vendor/pyodide/pyodide.mjs";
import * as ort from "./vendor/ort/ort.wasm.min.mjs";

const here = new URL(".", import.meta.url).href;
const SIZE = 19 * 3 * 2000;
const FEATURES = 1920;
const READ_SECONDS = 1860; // as in chiku_support/signals.py
let latest = 0;

const say = (text) => postMessage({ progress: text });

async function start() {
  say("Loading the tool. The first visit takes a little longer.");
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = here + "vendor/ort/";
  const [py, model, files] = await Promise.all([
    loadPyodide({ indexURL: here + "vendor/pyodide/", packages: ["numpy", "scipy"] }),
    fetch(here + "model/chiku_122k.onnx").then(body),
    fetch(here + "tool.zip").then(body),
  ]);
  py.unpackArchive(files, "zip", { extractDir: "/tool" });
  py.runPython("import sys; sys.path[:0] = ['/tool', '/tool/examples']");
  const bridge = py.pyimport("bridge");
  const network = await ort.InferenceSession.create(new Uint8Array(model), { executionProviders: ["wasm"] });
  say("");
  return { py, bridge, network };
}

async function body(response) {
  if (!response.ok) throw new Error("A part of the tool could not be loaded.");
  return response.arrayBuffer();
}

const ready = start();
ready.catch(() => {});

// A long recording is cut to the part the tool reads, so that a large file does not fill the memory.
async function needed(file) {
  const text = async (a, b) => new TextDecoder("latin1").decode(await file.slice(a, b).arrayBuffer());
  const head = await text(0, 256);
  const [begin, seconds, signals] = [head.slice(184, 192), head.slice(244, 252), head.slice(252, 256)].map(Number);
  if (!(begin > 0 && seconds > 0 && signals > 0 && signals < 2000)) return file.slice(0, 1 << 20);
  const counts = await text(256 + 216 * signals, 256 + 224 * signals);
  let values = 0;
  for (let i = 0; i < signals; i++) values += Number(counts.slice(8 * i, 8 * i + 8));
  return file.slice(0, begin + 2 * values * Math.ceil(READ_SECONDS / seconds));
}

async function readEeg(tool, file, turn) {
  const { py, bridge, network } = tool;
  const path = "/recording.edf";
  const started = performance.now();
  let views;
  try {
    if (file === "demo") bridge.demo(path);
    else {
      if (file.size <= 256) throw new Error("This file is empty.");
      py.FS.writeFile(path, new Uint8Array(await (await needed(file)).arrayBuffer()));
    }
    const proxy = bridge.read(path);
    views = proxy.toJs();
    proxy.destroy();
  } finally {
    if (py.FS.analyzePath(path).exists) py.FS.unlink(path);
  }
  const windows = views.length / SIZE;
  const rows = new Float32Array(windows * FEATURES);
  for (let i = 0; i < windows; i++) {
    say(`Chiku is reading the recording: ${i + 1} of ${windows}`);
    const input = new ort.Tensor("float32", views.slice(i * SIZE, (i + 1) * SIZE), [1, 19, 3, 2000]);
    const out = await network.run({ views: input });
    rows.set(out.features.data, i * FEATURES);
  }
  say("");
  const info = JSON.parse(bridge.finish(rows));
  info.seconds = Math.round((performance.now() - started) / 100) / 10;
  latest = turn;
  return { id: turn, info };
}

// A message meant for the user is raised in Python as signals.Problem. Any other error stays vague.
function explain(error) {
  const found = String(error.message || error).match(/Problem: ([^\n]+)/);
  if (found) return found[1];
  if (error.name === "PythonError") return "Something went wrong while reading this recording. Nothing was scored.";
  return error.message || "Something went wrong. Reload the page.";
}

async function answer({ turn, path, body }) {
  try {
    const tool = await ready;
    if (path === "/eeg") return { turn, ok: true, body: await readEeg(tool, body, turn) };
    if (JSON.parse(body).id !== latest || !latest) return { turn, ok: false, body: { error: "Add the EEG file again." } };
    return { turn, ok: true, body: JSON.parse(tool.bridge.score(body)) };
  } catch (error) {
    if (path === "/eeg") latest = 0;
    say("");
    return { turn, ok: false, body: { error: explain(error) } };
  }
}

let queue = Promise.resolve();
onmessage = (event) => {
  queue = queue.then(async () => postMessage(await answer(event.data)));
};
postMessage({ listening: true });
