"""Put the browser version of the tool together in ``_site``.

npm ci --prefix web        (Pyodide and ONNX Runtime, at the versions fixed in package-lock.json)
python web/build.py
python -m http.server --directory _site

The page is ``chiku_support/page.html`` and the Python code is that of the installed tool. Only the
encoder is exchanged, for ``web/encoder.py`` and the ONNX model.
"""

import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

WEB = Path(__file__).resolve().parent
ROOT, SITE = WEB.parent, WEB.parent / "_site"
MODULES = WEB / "node_modules"
CODE = "https://github.com/jeetblahiri/chiku-clinical-decision-support"

POLICY = (
    "default-src 'none'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; worker-src 'self' blob:; "
    "connect-src 'self'; style-src 'unsafe-inline'; form-action 'none'; base-uri 'none'"
)
NOTE = f"""<div class="warn" style="background:#eef4fd;border-color:#b9cfee"><strong>Everything runs in your browser.</strong>
Neither the recording nor the answers leave this computer. The cut-offs were set at IHBAS and MAX and do not carry over to other hospitals.
<a href="{CODE}">Code, models and limits</a><div class="hint" id="load" role="status"></div></div></header>"""
DEMO = """<div class="hint" style="margin-top:8px">No recording at hand? <button type="button" class="alt" id="demo" style="padding:5px 12px">Use a simulated one</button><br>It is computer-made, so its result means nothing.</div></div>"""


def replace(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def page():
    t = (ROOT / "chiku_support/page.html").read_text()
    t = replace(
        t, "<title>", f'<meta http-equiv="Content-Security-Policy" content="{POLICY}">\n<title>'
    )
    t = replace(t, "</div></header>", "</div>\n" + NOTE)
    t = replace(
        t,
        "The file stays on this computer.</div></div>",
        "The file stays on this computer.</div>" + DEMO,
    )
    t = replace(t, "<script>", '<script src="web.js"></script>\n<script>')
    (SITE / "index.html").write_text(t)


def tool():
    with zipfile.ZipFile(SITE / "tool.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("__init__", "edf", "signals", "decision"):
            z.write(ROOT / f"chiku_support/{name}.py", f"chiku_support/{name}.py")
        z.write(WEB / "encoder.py", "chiku_support/encoder.py")
        z.write(WEB / "bridge.py", "bridge.py")
        z.write(ROOT / "examples/make_demo_eeg.py", "examples/make_demo_eeg.py")
        for name in ("decision_model.npz", "decision_card.json"):
            z.write(ROOT / "weights" / name, f"weights/{name}")
        z.write(WEB / "model/field.npz", "weights/field.npz")


def runtimes():
    """Copy the runtimes and fetch the Python packages they need, checked against the lock file."""
    source, target = MODULES / "pyodide", SITE / "vendor/pyodide"
    target.mkdir(parents=True)
    for f in source.iterdir():
        if f.name.startswith("pyodide.asm.") or f.name in (
            "pyodide.mjs",
            "pyodide-lock.json",
            "python_stdlib.zip",
        ):
            shutil.copy2(f, target)
    version = json.loads((source / "package.json").read_text())["version"]
    packages = json.loads((source / "pyodide-lock.json").read_text())["packages"]
    todo, seen = ["numpy", "scipy"], set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        p = packages[name]
        todo += [d.lower() for d in p["depends"]]
        url = f"https://cdn.jsdelivr.net/pyodide/v{version}/full/{p['file_name']}"
        with urllib.request.urlopen(url, timeout=120) as r:
            data = r.read()
        assert (
            hashlib.sha256(data).hexdigest() == p["sha256"]
        ), f"{name} does not match the lock file"
        (target / p["file_name"]).write_bytes(data)
    target = SITE / "vendor/ort"
    target.mkdir()
    for name in ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"):
        shutil.copy2(MODULES / "onnxruntime-web/dist" / name, target)


if __name__ == "__main__":
    shutil.rmtree(SITE, ignore_errors=True)
    (SITE / "model").mkdir(parents=True)
    page()
    tool()
    runtimes()
    for name in ("web.js", "worker.js"):
        shutil.copy2(WEB / name, SITE)
    shutil.copy2(WEB / "model/chiku_122k.onnx", SITE / "model")
    size = sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file())
    print(f"_site is ready, {size / 1e6:.0f} MB")
