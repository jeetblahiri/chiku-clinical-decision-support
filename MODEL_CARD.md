# Model card

## Models

| File in `weights/` | What it is | Trained on |
| --- | --- | --- |
| `chiku_2.5m.pt` | Chiku encoder, 2,506,240 parameters. Used by the tool | Public EEG of Temple University Hospital, without labels |
| `chiku_122k.pt` | Smallest Chiku encoder, 122,448 parameters. Not used by the tool | The same |
| `decision_model.npz` | Linear readouts of the EEG, linear model of the answers and EEG scores, calibration | Diagnoses of 1,058 patients of IHBAS and MAX |
| `decision_card.json` | What was found in the study for each hospital and outcome | The same |

The encoders are frozen: no hospital recording was used to train them. The decision files hold weights, averages, shares and percentiles, and no row of any patient.

## Intended use

Research on decision support for people who have had episodes that may be epilepsy or a condition that resembles it. The next step is a prospective study in which clinicians keep the decision.

**Not intended for** clinical decisions, ruling out epilepsy, finding epileptic discharges, classifying seizure types, monitoring treatment, or people without episodes.

## Performance

Among patients who received an answer (about 70%), with the whole recording:

| Hospital | Sensitivity | Specificity | Epilepsy when "towards" | Epilepsy when "away" |
| --- | --- | --- | --- | --- |
| IHBAS | 88% | 91% | 98% | 41% |
| MAX | 81% | 87% | 94% | 36% |

These shares depend on how common epilepsy is. It was present in 83% of the study patients at IHBAS and 69% at MAX.

Speed on one core of a laptop processor: 0.65 seconds from opening the file to all EEG measures, and 9 milliseconds for ten seconds of EEG in the encoder. Peak memory was about 1.5 GB.

## What the decision rests on

- Mainly theta activity (4-8 Hz) and the relations between sites, with the frontal region leading, spread evenly through the recording.
- Not on the shape of waveforms. With every waveform destroyed and the rhythms kept, the AUC of Chiku was 0.724 against 0.719.

## Limits

1. **No test on new patients.** All results are retrospective, and the eight questions were settled after all patients had been seen.
2. **The histories may be too clear.** They were written by clinicians who often knew the diagnosis.
3. **The reference is the clinical diagnosis.** Few patients had it confirmed by video EEG.
4. **"Away" does not mean no epilepsy.** Stated chances are too low at the lower end, so the display is limited to about 30% to 98%.
5. **The gain from the EEG is uneven.** It was 0.076 in patients with reported discharges, and 0.011 (-0.011 to 0.034) in those without.
6. **First episodes are harder.** When the first episode lay within a year, the AUC was 0.851 at IHBAS and 0.756 at MAX with all questions and the EEG.
7. **The external test is not a clean confirmation.** In the third centre the two diagnoses were recorded at different times. Among patients with similar dates the AUC was 0.621 (0.444-0.783).
8. **A new hospital needs its own calibration.** The cut-offs did not transfer to the third centre.
9. **Slowing is not specific to epilepsy.** Conditions or drugs that slow the background could mislead the tool.
10. **With a full recording, classical EEG measures do as well as Chiku.** The advantage of Chiku was seen with ten seconds of EEG.
