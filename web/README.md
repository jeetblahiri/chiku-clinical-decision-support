# Browser version

The same tool as a page without a server: **https://jeetblahiri.github.io/chiku-clinical-decision-support/**

- The page and the Python code are those of [`chiku_support`](../chiku_support). Python runs in the browser with [Pyodide](https://pyodide.org).
- PyTorch does not run there, so the Chiku network is run by [ONNX Runtime](https://onnxruntime.ai) (`model/chiku_2.5m.onnx`), and its fixed front end is written in NumPy (`encoder.py`).
- All parts are served from the page itself, and its security policy allows no connection to any other address.
- On 27 recordings and 108 results it gave the same outcomes as the installed tool. Stated chances differed by less than 0.000001.

To build it:

```bash
npm ci --prefix web --ignore-scripts
python web/build.py
python -m http.server --directory _site
```

`export.py` writes the two files in `model/` from the released checkpoint. It also needs `onnx` and `onnxscript`. A push to `main` publishes the page through [`pages.yml`](../.github/workflows/pages.yml).
