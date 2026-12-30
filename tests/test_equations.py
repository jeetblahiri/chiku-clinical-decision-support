"""The equations printed in the paper give the same result as the tool, on a made-up recording."""

import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples"), str(ROOT / "tests")]

import equations  # noqa: E402
from chiku.physics import _POS, CH19  # noqa: E402
from chiku_support import decision, encoder, signals  # noqa: E402
from make_demo_eeg import simulate, write_edf  # noqa: E402

FORM = json.loads((ROOT / "examples/answers.json").read_text())


class Equations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "demo.edf"
            write_edf(path, simulate())
            cls.tool = signals.features(path)[0]
            whole, first, mask, _ = signals.prepare(path)
        saved = torch.load(encoder.WEIGHTS / "chiku_122k.pt", map_location="cpu", weights_only=True)
        weights = {k[4:]: v.numpy() for k, v in saved["state"].items() if k.startswith("enc.")}
        sites = np.array([_POS[c] for c in CH19])
        read = lambda x: equations.encoder(weights, equations.views(x.astype(float), sites, mask))
        both = [equations.classical(x.astype(float)) for x in whole]  # 30 windows, so all are read
        panel = np.array([p for p, _ in both])
        cls.own = {
            "chiku": np.mean([read(x) for x in whole], 0),
            "first": read(first[0]),
            "panel": np.r_[panel.mean(0), panel.std(0)],
            "lag": np.mean([k for _, k in both], 0),
        }
        cls.P, _ = decision.load()

    def test_features(self):
        for k, v in self.own.items():
            np.testing.assert_allclose(v, self.tool[k], atol=2e-3, err_msg=k)

    def test_results(self):
        g = np.random.default_rng(0)
        rows = [decision.answers(FORM)]
        for _ in range(20):
            x = np.array([g.uniform(0, 6), g.uniform(5, 80), *g.integers(0, 2, 6)], float)
            x[g.random(8) < 0.2] = np.nan
            rows.append(x)
        for x, h, mode in itertools.product(rows, (0, 1), decision.MODES):
            e = [self.P["w_" + k] @ self.own[k] + self.P["b_" + k] for k in decision.MODES[mode]]
            _, p, zone, _ = equations.result(self.P, x, e, h, mode)
            tool = decision.predict(self.P, x, self.tool, str(h), mode)
            self.assertAlmostEqual(p, tool["p"], places=4)
            self.assertEqual(zone, tool["zone"])

    def test_example_of_the_paper(self):
        e = [self.P["w_" + k] @ self.own[k] + self.P["b_" + k] for k in decision.MODES["full"]]
        s, p, zone, _ = equations.result(self.P, decision.answers(FORM), e, 1, "full")
        self.assertEqual((round(s, 2), round(p, 2), zone), (1.46, 0.90, "epilepsy"))


if __name__ == "__main__":
    unittest.main()
