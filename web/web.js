// Connects the page to the worker, in place of the local server that the installed tool uses.
(() => {
  const source = `import ${JSON.stringify(new URL("worker.js", location.href).href)};`;
  // A worker made from a blob obeys the security policy of this page, which allows no outside connection.
  const worker = new Worker(URL.createObjectURL(new Blob([source], { type: "text/javascript" })), { type: "module" });
  const open = new Map();
  let turn = 0;
  let failed = "";
  const status = document.getElementById("fs");
  const note = document.getElementById("load");

  const listening = new Promise((done) => {
    worker.onmessage = ({ data }) => {
      if (data.listening) return done();
      if ("progress" in data) {
        note.textContent = data.progress;
        if (open.size && data.progress) status.textContent = data.progress;
        return;
      }
      open.get(data.turn)?.({ ok: data.ok, json: async () => data.body });
      open.delete(data.turn);
    };
    worker.onerror = () => {
      failed = "The tool could not start in this browser. Try a current version of Chrome, Edge, Firefox or Safari.";
      note.textContent = failed;
      for (const reply of open.values()) reply({ ok: false, json: async () => ({ error: failed }) });
      open.clear();
      done();
    };
  });

  window.api = async (path, body) => {
    await listening;
    if (failed) throw new Error(failed);
    return new Promise((reply) => {
      open.set(++turn, reply);
      worker.postMessage({ turn, path, body });
    });
  };

  document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("demo").onclick = () => {
      document.getElementById("file").value = "";
      load("demo"); // defined by the page
    };
  });
})();
