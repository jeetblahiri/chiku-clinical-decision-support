"""The decision model: eight answers and the EEG scores, joined by one linear rule per mode."""

import json
import math

import numpy as np

from .encoder import WEIGHTS
from .signals import Problem

HOSPITALS = {"IHBAS": "0", "MAX": "1"}
QUESTIONS = [
    "years since first episode",
    "age now",
    "female",
    "mood or behaviour",
    "breath, heart or sweating",
    "pain, numbness or weakness",
    "froths at the mouth",
    "bites tongue",
]
YES_NO = {"mood": 3, "breath": 4, "pain": 5, "froth": 6, "tongue": 7}
MODES = {"full": ("chiku", "panel", "lag"), "quick": ("first",)}
YEARS = dict(days=1 / 365.25, weeks=7 / 365.25, months=1 / 12, years=1.0)


def load():
    """The fitted parameters, and what was found in the study for each hospital and outcome."""
    with np.load(WEIGHTS / "decision_model.npz") as z:
        parameters = dict(z)
    return parameters, json.loads((WEIGHTS / "decision_card.json").read_text())


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def answers(form):
    """Form values -> the eight inputs of the model. An answer that is not known becomes nan."""
    x = np.full(8, np.nan)
    age, since = form.get("age"), form.get("since")
    if not _number(age) or not 0 < age <= 110:
        raise Problem("Enter the patient's age in years.")
    x[1] = age
    if form.get("sex") not in ("female", "male"):
        raise Problem("Choose the patient's sex.")
    x[2] = form["sex"] == "female"
    if since is not None:
        if not _number(since) or since < 0 or form.get("unit") not in YEARS:
            raise Problem("Enter how long ago the first episode was.")
        years = since * YEARS[form["unit"]]
        if years > age + 1:
            raise Problem("The first episode can't be longer ago than the patient's age.")
        x[0] = math.log1p(12 * min(years, 80))
    for name, i in YES_NO.items():
        if form.get(name) not in ("yes", "no", "unknown"):
            raise Problem("Answer every question, or choose Not known.")
        if form[name] != "unknown":
            x[i] = form[name] == "yes"
    return x


def predict(P, x, F, hospital, mode):
    """Score one patient.

    P: parameters from ``load``. x: the eight inputs. F: EEG features from ``signals.features``.
    hospital: "0" for IHBAS, "1" for MAX. mode: "full" or "quick".
    ``parts`` holds the effect of each answer and of the EEG in log-odds, so they add up exactly.
    """
    h = int(hospital)
    q = lambda k: P[f"{mode}_{k}"]
    eeg = np.array([F[k] @ P["w_" + k] + P["b_" + k] for k in MODES[mode]])
    x = np.asarray(x, float)
    unknown = np.isnan(x)
    z = np.clip((np.where(unknown, q("fill")[h], x) - q("cen")[h]) / q("sd"), -4, 4)
    v = np.r_[z, (eeg - q("ce")[h]) / q("se")] * q("coef")
    score = v.sum() + q("int")
    slope, offset, cut, width = q("cal")[h]
    zone = "unclear" if abs(score - cut) < width else "epilepsy" if score > cut else "away"
    return dict(
        score=float(score),
        p=float(1 / (1 + np.exp(-(slope * score + offset)))),
        zone=zone,
        parts=[float(t) for t in slope * v[:8]] + [float(slope * v[8:].sum())],
        base=float(P["base"][h]),
        unknown=int(unknown.sum()),
    )


def report(P, card, form, eeg):
    """The result as it is shown: outcome, limited chance, contributions and the background in context.

    form: hospital, mode, age, sex, since, unit, mood, breath, pain, froth, tongue.
    eeg: the output of ``signals.features``.
    """
    if form.get("hospital") not in HOSPITALS or form.get("mode") not in MODES:
        raise Problem("Choose the hospital.")
    F, shown, info = eeg
    hospital, mode = form["hospital"], form["mode"]
    h = HOSPITALS[hospital]
    r = predict(P, answers(form), F, h, mode)
    ref = P["ref"][int(h)]
    steps = np.linspace(0, 1, len(ref))
    # log power, theta share, main rhythm frequency and theta synchrony, ranked among mimickers
    values = shown[[0, 2, 6, 7]]
    r["rank"] = [int(round(100 * np.interp(v, ref[:, j], steps))) for j, v in enumerate(values)]
    study = card["arms"][mode][hospital]
    r["among"] = study[r["zone"]]["epilepsy"]
    r["age_ok"] = bool(P["age"][0] <= form["age"] <= P["age"][1])
    r["info"] = info
    if r["zone"] == "unclear":
        del r["p"]
    else:  # never claim more certainty than the study showed
        low, high = study["limits"]
        r["limit"] = "low" if r["p"] < low else "high" if r["p"] > high else ""
        r["p"] = min(max(r["p"], low), high)
    del r["score"]
    return r
