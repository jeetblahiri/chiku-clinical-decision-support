"""EEG file -> Chiku features, classical background measures and the values shown to the clinician.

No patient field of the file is used, and nothing here looks for spikes or other epileptic discharges.
"""

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt, welch

from . import encoder
from .edf import CH, FS, WIN, condition, segments

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
FILTERS = {b: butter(3, f, btype="band", fs=FS, output="sos") for b, f in BANDS.items()}
FRONT = [0, 1, 2, 3, 4, 5, 6]
POSTERIOR = [12, 13, 14, 15, 16, 17, 18]
LEFT = [0, 2, 3, 7, 8, 12, 13, 17]
RIGHT = [1, 6, 5, 11, 10, 16, 15, 18]  # mirror images of LEFT, in the same order

SKIP_SECONDS = 60  # the opening minute is not used
READ_SECONDS = 1860  # up to minute 31
MIN_WINDOWS = 6


class Problem(Exception):
    """A recording or an answer that cannot be used. The message is written for the user."""


def windows(path):
    """Clean ten-second windows, the mask of recorded sites, window start times (s) and the total count."""
    try:
        stretches, mask = segments(str(path), READ_SECONDS)
    except Exception:
        raise Problem("This file could not be read as an EDF recording.")
    if mask is None:
        raise Problem("Fewer than 16 of the 19 standard scalp channels were found.")
    kept, starts, bad, clock, total = [], [], [], 0.0, 0
    for x, fs in stretches:
        y = np.clip(condition(x, fs), -3000, 3000)
        skip = max(0, int((SKIP_SECONDS - clock) * FS)) if clock < SKIP_SECONDS else 0
        n = max(0, (y.shape[1] - skip) // WIN)
        if n:
            w = y[:, skip : skip + n * WIN].reshape(19, n, WIN).transpose(1, 0, 2)
            rms = np.sqrt((w**2).mean(-1))[:, mask]
            usable = (rms > 0.5) & (rms < 250)
            clean = usable.all(1)
            bad.append(~usable)
            kept.append(w[clean])
            starts.append((clock + skip / FS + 10 * np.arange(n))[clean])
            total += n
        clock += x.shape[1] / fs
    if sum(map(len, kept)) < MIN_WINDOWS:
        raise Problem(_why_unusable(sum(map(len, kept)), total, bad, mask))
    return np.concatenate(kept), mask, np.concatenate(starts), total


def _why_unusable(clean, total, bad, mask):
    if total < MIN_WINDOWS:
        return "This recording is too short. At least 2 minutes are needed."
    rate = np.concatenate(bad).mean(0)
    dead = [CH[i] for i, v in zip(np.flatnonzero(mask), rate) if v > 0.5]
    if len(dead) > 3:
        return "Most channels have no usable signal in this recording. Try another recording."
    if dead:
        return (
            f"No usable signal from {', '.join(dead)} for most of the recording. "
            "The tool needs every channel to work. Try another recording."
        )
    return (
        f"Only {clean} of {total} ten-second stretches are clean. "
        f"At least {MIN_WINDOWS} are needed. Try another recording."
    )


def _log_bands(f, p):
    return {
        b: np.log(p[..., (f >= lo) & (f < hi)].mean(-1) + 1e-6) for b, (lo, hi) in BANDS.items()
    }


def panel(x):
    """Classical description of the background: a panel of measures, and phase coupling between sites."""
    x = x - x.mean(1, keepdims=True)
    f, p = welch(x, FS, nperseg=800, axis=-1)
    lp, band = np.log(p + 1e-6), _log_bands(f, p)

    # straight-line trend of the spectrum in log-log space, fitted outside the main rhythm
    trend = ((f >= 2) & (f < 6)) | ((f > 14) & (f < 40))
    trend &= abs(f - 25) > 0.0
    basis = np.stack([np.ones(trend.sum()), np.log(f[trend])], 1)
    line = np.einsum("km,wcm->wck", np.linalg.pinv(basis), lp[..., trend])
    above = lambda q: lp[..., q] - (line[..., :1] + line[..., 1:] * np.log(f[q]))
    rhythm = (f >= 6) & (f <= 13)
    peak = np.maximum(above(rhythm), 0) + 1e-6
    share = p[..., (f >= 1) & (f < 30)]
    share = share / share.sum(-1, keepdims=True)
    per_site = [
        line[..., 1],  # slope of the spectrum
        line[..., 0],  # its offset
        peak.max(-1),  # height of the main rhythm
        (peak * f[rhythm]).sum(-1) / peak.sum(-1),  # its frequency
        band["alpha"] - band["theta"],
        above((f >= 4) & (f < 8)).mean(-1),  # theta above the trend
        -(share * np.log(share + 1e-12)).sum(-1),  # spectral entropy
    ]
    layout = [band[b][:, POSTERIOR].mean(1) - band[b][:, FRONT].mean(1) for b in BANDS]
    layout += [np.abs(band[b][:, LEFT] - band[b][:, RIGHT]).mean(1) for b in BANDS]
    layout += [band[b][:, LEFT] - band[b][:, RIGHT] for b in ("theta", "alpha")]
    blocks = [
        np.concatenate(per_site, 1),
        np.concatenate([v[:, None] if v.ndim == 1 else v for v in layout], 1),
    ]

    coupling, pair = [], np.triu_indices(19, 1)
    for b in ("theta", "alpha"):
        z = hilbert(sosfiltfilt(FILTERS[b], x, axis=-1), axis=-1)[..., 100:-100:4]
        u = z / np.abs(z)
        locking = np.abs(np.imag(np.einsum("wit,wjt->wij", u, u.conj()))) / u.shape[-1]
        between = locking[:, pair[0], pair[1]]
        coupling += [between.mean(0), locking.mean((0, 2)), [between.mean()]]
        envelope = np.abs(z)
        envelope = envelope - envelope.mean(-1, keepdims=True)
        power = (envelope**2).mean(-1) + 1e-9
        memory = [
            ((envelope[..., h:] * envelope[..., :-h]).mean(-1) / power).mean(1)
            for h in (25, 50, 100)
        ]
        blocks += [np.stack(memory, 1), np.log(np.abs(z)).std(-1)]
    m = np.concatenate(blocks, 1)
    return np.concatenate([m.mean(0), m.std(0)]), np.concatenate([np.ravel(v) for v in coupling])


def background(x):
    """Ten background signals at every site from 90 windows: [10, 19]. Used for display only.

    Order: log power, log shares of delta, theta, alpha and beta, slowing, main rhythm frequency,
    theta synchrony, alpha synchrony, steadiness.
    """
    x = x - x.mean(1, keepdims=True)
    x = x - x.mean(-1, keepdims=True)
    f = np.fft.rfftfreq(400, 1 / FS)
    s = np.fft.rfft(x.reshape(90, 19, 5, 400) * np.hanning(400), axis=-1)
    power = (np.abs(s) ** 2).mean(2)
    inside = lambda lo, hi: (f >= lo) & (f < hi)
    typical = np.median(power, 0)
    total = typical[:, inside(1, 30)].sum(-1)
    share = {b: typical[:, inside(*v)].sum(-1) / total for b, v in BANDS.items()}
    slow = inside(4, 13)
    frequency = (typical[:, slow] * f[slow]).sum(-1) / typical[:, slow].sum(-1)
    slowing = np.log((share["delta"] + share["theta"]) / (share["alpha"] + share["beta"]))

    def synchrony(lo, hi):
        """Imaginary part of coherency, blind to activity that reaches two sites at the same instant."""
        q = s[..., inside(lo, hi)].transpose(1, 0, 2, 3).reshape(19, -1)
        c = q @ q.conj().T
        d = np.sqrt(np.real(np.diag(c)))
        return np.abs(np.imag(c / d[:, None] / d)).sum(1) / 18

    steadiness = -np.log(power[..., slow].sum(-1)).std(0)
    rows = [np.log(total), *[np.log(share[b]) for b in BANDS], slowing, frequency]
    rows += [synchrony(4, 8), synchrony(8, 13), steadiness]
    return np.stack(rows).astype(np.float32)


def prepare(path):
    """Everything except the encoder: the windows it has to read, and what is already known."""
    w, mask, starts, total = windows(path)
    n = len(w)
    spread = lambda k, m: np.linspace(0, m - 1, min(k, m)).round().astype(int)
    # the study stored its windows in reduced precision, so the same steps are kept here
    w60 = w[np.unique(spread(60, n))].astype(np.float16).astype(np.float32)
    w30 = w60[spread(30, len(w60))]
    w90 = np.clip(w[np.arange(90) % min(n, 90)], -3200, 3200)
    w90 = np.round(w90 * 10).astype(np.int16).astype(np.float32) / 10
    measures, coupling = panel(w60)
    found = {"panel": np.nan_to_num(measures), "lag": np.nan_to_num(coupling)}
    info = dict(clean=n, total=total, channels=int(mask.sum()), first=float(starts[0]))
    return w30, w90[:1], mask, (found, background(w90).mean(1), info)


def features(path):
    """Everything the decision model and the display need from one recording."""
    whole, first, mask, (found, shown, info) = prepare(path)
    found["chiku"] = encoder.embed(whole, mask).mean(0)
    found["first"] = encoder.embed(first, mask)[0]
    return found, shown, info
