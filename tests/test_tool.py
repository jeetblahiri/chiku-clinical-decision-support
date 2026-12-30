"""Checks of the tool on a made-up recording. No patient data is needed.

python -m unittest discover -s tests
"""

import http.client
import importlib.util
import json
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

from chiku_support import app, decision, encoder, signals  # noqa: E402
from chiku_support.edf import CH  # noqa: E402
from make_demo_eeg import simulate, write_edf  # noqa: E402

FORM = json.loads((ROOT / "examples/answers.json").read_text())


class Tool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.edf = Path(cls.folder.name) / "demo.edf"
        cls.x = simulate()
        write_edf(cls.edf, cls.x)
        cls.eeg = signals.features(cls.edf)
        cls.P, cls.card = decision.load()

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def write(self, x, labels=CH):
        path = Path(self.folder.name) / "other.edf"
        write_edf(path, x, labels)
        return path

    def report(self, **changes):
        return decision.report(self.P, self.card, FORM | changes, self.eeg)

    def test_encoders(self):
        for name, size, width in (("2.5M", 2_506_240, 160), ("122K", 122_448, 48)):
            model = encoder.load(name)
            self.assertEqual(sum(p.numel() for p in model.enc.parameters()), size)
            out = encoder.embed(self.x[None, :, :2000], np.ones(19, bool), name)
            self.assertEqual(out.shape, (1, 40 * width))
            self.assertTrue(np.isfinite(out).all())

    def test_browser_front_end(self):
        spec = importlib.util.spec_from_file_location("web_encoder", ROOT / "web/encoder.py")
        web = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(web)
        web.WEIGHTS = ROOT / "web/model"
        for missing in ([], [4], [0, 11, 18]):
            mask = np.ones(19, bool)
            mask[missing] = False
            x = (self.x[None, :, :2000] * mask[:, None]).astype(np.float32)
            views = encoder.load().front(torch.from_numpy(x), torch.from_numpy(mask[None]))[0]
            np.testing.assert_allclose(web.inputs(x, mask), views.numpy(), atol=1e-3)

    def test_features(self):
        F, shown, info = self.eeg
        self.assertEqual({k: v.shape for k, v in F.items()}, {k: self.P["w_" + k].shape for k in F})
        self.assertEqual((shown.shape, info["channels"], info["total"]), ((10,), 19, 30))
        self.assertAlmostEqual(info["first"], 60)

    def test_channel_order_and_old_names(self):
        old = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
        path = self.write(self.x[::-1], [old.get(c, c) for c in CH[::-1]])
        for k, v in signals.features(path)[0].items():
            np.testing.assert_allclose(v, self.eeg[0][k], rtol=1e-4, atol=1e-4)

    def test_parts_add_up(self):
        for mode in decision.MODES:
            for hospital, h in decision.HOSPITALS.items():
                x = decision.answers(FORM)
                r = decision.predict(self.P, x, self.eeg[0], h, mode)
                slope, offset, *_ = self.P[mode + "_cal"][int(h)]
                whole = sum(r["parts"]) + slope * self.P[mode + "_int"] + offset
                self.assertAlmostEqual(np.log(r["p"] / (1 - r["p"])), whole, places=6)

    def test_shown_chance_stays_within_the_study(self):
        for hospital in decision.HOSPITALS:
            for mode in decision.MODES:
                low, high = self.card["arms"][mode][hospital]["limits"]
                for since in (0, 0.1, 3, 25):
                    for sign in ("yes", "no"):
                        r = self.report(
                            hospital=hospital, mode=mode, since=since, froth=sign, mood=sign
                        )
                        self.assertEqual("p" in r, r["zone"] != "unclear")
                        if "p" in r:
                            self.assertTrue(low <= r["p"] <= high)

    def test_unknown_answers_have_no_effect(self):
        unknown = dict.fromkeys(decision.YES_NO, "unknown") | {"since": None}
        r = self.report(**unknown)
        self.assertEqual(r["unknown"], 6)
        np.testing.assert_allclose([r["parts"][i] for i in (0, 3, 4, 5, 6, 7)], 0, atol=0.02)

    def test_bad_answers_are_refused(self):
        for bad in (
            dict(age=None), dict(age=400), dict(age=float("nan")), dict(sex=""), dict(since=60),
            dict(since=-1), dict(unit="ages"), dict(froth="maybe"), dict(hospital="other"), dict(mode="x"),
        ):  # fmt: skip
            with self.subTest(bad), self.assertRaises(signals.Problem):
                self.report(**bad)

    def test_bad_recordings_are_refused(self):
        flat = self.x.copy()
        flat[4] = 0
        text = Path(self.folder.name) / "text.edf"
        text.write_text("not a recording" * 100)
        for name, path, message in (
            ("text", lambda: text, "could not be read"),
            ("short", lambda: self.write(self.x[:, : 90 * 256]), "too short"),
            ("few channels", lambda: self.write(self.x[:12], CH[:12]), "Fewer than 16"),
            ("flat channel", lambda: self.write(flat), "No usable signal from Fz"),
        ):
            with self.subTest(name), self.assertRaisesRegex(signals.Problem, message):
                signals.features(path())

    def test_page(self):
        app.Handler.parameters, app.Handler.card = self.P, self.card
        server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]

        def call(method, path, body=None, headers={}):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
            c.request(method, path, body, headers)
            r = c.getresponse()
            return r.status, r.read()

        try:
            self.assertEqual(call("GET", "/")[0], 200)
            self.assertEqual(call("GET", "/weights/decision_model.npz")[0], 404)
            status, body = call("POST", "/eeg", self.edf.read_bytes())
            self.assertEqual(status, 200)
            form = json.dumps(FORM | {"id": json.loads(body)["id"]})
            status, body = call("POST", "/score", form)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["zone"], self.report()["zone"])
            self.assertEqual(call("POST", "/score", json.dumps(FORM))[0], 400)
            self.assertEqual(call("POST", "/score", "{")[0], 400)
            self.assertEqual(call("POST", "/eeg", b"x" * 5000)[0], 400)
            self.assertEqual(
                call("POST", "/score", form, {"Origin": "http://other.example"})[0], 403
            )
            self.assertEqual(call("GET", "/", headers={"Host": "other.example"})[0], 403)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
