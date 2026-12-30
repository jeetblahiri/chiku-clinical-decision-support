"""What ``worker.js`` calls: the steps of ``signals.features`` with the network run outside Python."""

import json

import numpy as np
from chiku_support import decision, encoder, signals

parameters, card = decision.load()
waiting, recording = None, None


def read(path):
    """Prepare a recording and return the views the network has to read, one row for each window."""
    global waiting, recording
    waiting = recording = None
    whole, first, mask, rest = signals.prepare(path)
    waiting = rest
    return encoder.inputs(np.concatenate([whole, first]), mask).ravel()


def finish(rows):
    """Take the output of the network for those windows and keep the features of the recording."""
    global waiting, recording
    rows = np.asarray(rows, np.float32).reshape(-1, 1920)
    found, shown, info = waiting
    found["chiku"], found["first"] = rows[:-1].mean(0), rows[-1]
    recording, waiting = (found, shown, info), None
    return json.dumps(info)


def score(form):
    return json.dumps(decision.report(parameters, card, json.loads(form), recording))


def demo(path):
    from make_demo_eeg import simulate, write_edf

    write_edf(path, simulate())
