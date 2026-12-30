# Chiku decision support

A fast, lightweight decision support tool for suspected epilepsy. It joins **Chiku**, an EEG foundation model of only 122 thousand parameters, with eight questions about the patient and the episodes, and answers in one of three ways: towards epilepsy, away from it, or unclear.

This is the code and the trained model of the paper **Foundation Models in Clinical Decision Support for Suspected Epilepsy: A Fast, Lightweight and Interpretable System** by Jeet Bandhu Lahiri and Siddharth Panwar.

> **Research use only.** The tool has not been tested on new patients and is not a medical device. It must not be used to diagnose, treat or rule out epilepsy.

## Use it in the browser

**[Open the tool](https://jeetblahiri.github.io/chiku-clinical-decision-support/)**. Nothing has to be installed. Everything runs inside the browser, so neither the recording nor the answers leave the computer. The first visit loads about 45 MB. A simulated recording is offered on the page.

## Install it

Use Python 3.12. No graphics processor is needed.

```bash
git clone https://github.com/jeetblahiri/chiku-clinical-decision-support.git
cd chiku-clinical-decision-support
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python examples/make_demo_eeg.py demo.edf      # a made-up recording, not from a person
python -m chiku_support app                    # then open http://127.0.0.1:8765
```

The same from the command line:

```bash
python -m chiku_support score demo.edf examples/answers.json
```

The page answers only the computer it runs on. A recording is read, its features are kept in memory until the app stops, and the temporary copy is deleted at once.

## What it needs

- **EEG:** an EDF file with at least 16 of the 19 standard 10-20 sites, every recorded channel working, and at least two minutes long. The first minute is skipped.
- **Answers:** age, sex, time since the first episode, and whether the episodes come with changes in mood or behaviour, breathlessness or palpitations, pain or numbness, froth at the mouth, or a tongue bite. All but age and sex can be "not known".
- **Hospital:** IHBAS or MAX. The cut-offs were set in these two hospitals and **do not carry over to others**.

It reads the lasting background of the EEG. It does not look for spikes or other epileptic discharges, so the recording should still be read as usual.

## How well it works

AUC in 1,058 patients, each scored by a version that had not seen that patient. The mean of the two hospitals is given with its 95% interval.

| Information used | AUC |
| --- | --- |
| Eight answers | 0.815 (0.785-0.844) |
| Eight answers and 10 seconds of EEG | 0.837 (0.809-0.863) |
| Eight answers and the whole recording | 0.854 (0.827-0.878) |

- A result *away* from epilepsy does not rule it out: about four in ten of these patients had epilepsy.
- The gain from the EEG is not established in patients whose recordings showed no epileptic discharges.
- In a third centre the EEG part reached 0.780 with the whole recording and 0.691 with ten seconds, but the date of the recording alone reached 0.774, so this is not a clean confirmation.

[MODEL_CARD.md](MODEL_CARD.md) gives the full list of limits.

## Contents

| Folder | What is inside |
| --- | --- |
| [`chiku_support/`](chiku_support) | The tool: EDF reader, EEG measures, decision model, web page |
| [`chiku/`](chiku) | The Chiku encoder, copied from [the Chiku repository](https://github.com/jeetblahiri/chiku) |
| [`weights/`](weights) | Pretrained encoders and the trained decision model |
| [`web/`](web) | The browser version, published on GitHub Pages |
| [`examples/`](examples) | A made-up recording and example answers |
| [`tests/`](tests) | Checks that need no patient data, and the equations of the paper written out on their own |
| [`study/`](study) | The analysis scripts of the paper |
| [`results/`](results) | Summary results, with no patient-level data |

## Use the encoder alone

```python
import numpy as np
from chiku_support.encoder import embed

windows = np.random.randn(2, 19, 2000) * 20    # microvolts, 200 Hz, sites as in chiku_support/edf.py
features = embed(windows, np.ones(19, bool))   # [2, 1920]
larger = embed(windows, np.ones(19, bool), "2.5M")    # [2, 6400], not used by the tool
```

## Check the installation

```bash
python -m unittest discover -s tests
```

## Data

Recordings and clinical records are not included and cannot be shared here. Never commit an EDF file, a workbook or `study/settings_local.json`; `.gitignore` excludes them.

## Citation

See [CITATION.cff](CITATION.cff). The encoder is described in *Beyond scaling: how architecture, training dynamics, and readout shape EEG foundation models*, arXiv:2612.42653.

## License

The code and the trained models are released under the [MIT License](LICENSE). The license does not make the tool suitable for clinical use: it is for research only.
