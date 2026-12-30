"""Where the private inputs are. Copy settings_local.example.json to settings_local.json and fill it in.

settings_local.json is ignored by Git. It must never be shared, because it can hold patient numbers.
"""

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_file = Path(__file__).with_name("settings_local.json")
_local = json.loads(_file.read_text()) if _file.exists() else {}


def _path(name, default):
    return Path(_local.get(name, REPO / "data" / default))


RECORDINGS = _path("recordings", "raw/recordings")  # EDF files, by hospital and diagnosis
WORKBOOKS = _path("workbooks", "raw/workbooks")  # clinical spreadsheets
EARLIER_STUDY = _path("earlier_study", "raw/earlier_study")  # recordings of an earlier study
SME_STUDY = _path("sme_study", "raw/sme_study")  # code and epochs of the SME study
TUEP = _path("tuep", "raw/tuh_eeg_epilepsy")  # public epilepsy corpus of Temple University Hospital
RUNS = _path("runs", "runs")  # Chiku training runs, one folder with embed.pt each
SERVER = _local.get("server", "/server/")  # leading part of the paths recorded on the GPU server
SCRATCH = _local.get("scratch", "/tmp/chiku_study")  # temporary files on the GPU server
SAME_PATIENT = _local.get("same_patient", {})  # second hospital number -> first, for repeat patients
