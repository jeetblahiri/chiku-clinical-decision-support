"""Write the two model files of the browser version from the released checkpoint.

python web/export.py        (needs torch, onnx and onnxscript)
"""

import sys
from pathlib import Path

import numpy as np
import onnx
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chiku.physics import CH19, degrees, position, real_sph  # noqa: E402
from chiku_support import encoder  # noqa: E402


class Network(torch.nn.Module):
    """The encoder followed by the averages and maxima of ``encoder.embed``."""

    def __init__(self):
        super().__init__()
        self.enc = encoder.load("122K").enc

    def forward(self, views):
        h = self.enc(views)
        parts = [h.mean((1, 2)), h.amax((1, 2)), h.mean(2).flatten(1), h.amax(2).flatten(1)]
        return torch.cat(parts, -1)


if __name__ == "__main__":
    out = ROOT / "web/model"
    out.mkdir(exist_ok=True)
    torch.onnx.export(
        Network().eval(),
        (torch.zeros(1, 19, 3, 2000),),
        out / "chiku_122k.onnx",
        input_names=["views"],
        output_names=["features"],
        opset_version=20,
        dynamo=True,
        external_data=False,
    )
    model = onnx.load(out / "chiku_122k.onnx")
    for item in [
        model,
        model.graph,
        *model.graph.node,
        *model.graph.value_info,
    ]:  # drop debug notes
        item.ClearField("metadata_props")
        item.ClearField("doc_string")
    for item in [*model.graph.input, *model.graph.output, *model.graph.initializer]:
        item.ClearField("metadata_props")
        item.ClearField("doc_string")
    onnx.save(model, out / "chiku_122k.onnx")
    sites = np.stack([position(c) for c in CH19])
    np.savez(out / "field.npz", harmonics=real_sph(5, sites), degree=degrees(5))
