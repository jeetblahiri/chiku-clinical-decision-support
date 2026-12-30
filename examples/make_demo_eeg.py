"""Write a made-up EEG recording, so that the tool can be tried without any patient data.

python examples/make_demo_eeg.py demo.edf

The signal is coloured noise with a 10 Hz rhythm at the back of the head. It is not from a person,
and a result obtained with it means nothing.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chiku_support.edf import CH  # noqa: E402

FS = 256


def simulate(seconds=360, seed=0):
    """[19, samples] in microvolts."""
    g = np.random.default_rng(seed)
    n = seconds * FS
    f = np.fft.rfftfreq(n, 1 / FS)
    shape = 1 / np.maximum(f, 0.5)
    noise = lambda k: np.fft.irfft(np.fft.rfft(g.normal(size=(k, n))) * shape, n)
    x = 0.8 * noise(19) + 0.6 * noise(1)
    x *= 12 / x.std(1, keepdims=True)
    t = np.arange(n) / FS
    swell = 1 + 0.5 * np.sin(2 * np.pi * 0.1 * t)
    for i, site in enumerate(CH):
        size = {"O": 14, "P": 9, "T": 4, "C": 4}.get(site[0], 2)
        x[i] += size * swell * np.sin(2 * np.pi * 10 * t + g.uniform(0, 0.6))
    return x


def write_edf(path, x, labels=CH, fs=FS):
    """Minimal EDF writer with one-second records and an anonymous header."""
    n, seconds, top = len(x), x.shape[1] // fs, 3200
    pad = lambda v, k: str(v).ljust(k)[:k]
    fields = [("EEG {}-Ref", 16), ("", 80), ("uV", 8), (-top, 8), (top, 8), (-32768, 8), (32767, 8)]
    fields += [("", 80), (fs, 8), ("", 32)]
    head = (
        pad(0, 8) + pad("X X X X", 80) + pad("Startdate X X X simulated", 80) + "01.01.0000.00.00"
    )
    head += pad(256 * (n + 1), 8) + pad("", 44) + pad(seconds, 8) + pad(1, 8) + pad(n, 4)
    head += "".join(pad(str(v).format(c), k) for v, k in fields for c in labels)
    y = np.clip(np.round((x + top) / (2 * top) * 65535 - 32768), -32768, 32767).astype("<i2")
    y = y[:, : seconds * fs].reshape(n, seconds, fs).transpose(1, 0, 2)
    Path(path).write_bytes(head.encode("ascii") + y.tobytes())


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "demo.edf"
    write_edf(out, simulate())
    print("wrote", out)
