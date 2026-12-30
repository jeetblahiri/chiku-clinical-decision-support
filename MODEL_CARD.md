# Model card

## Models

| File in `weights/` | What it is | Trained on |
| --- | --- | --- |
| `chiku_122k.pt` | Smallest Chiku encoder, 122,448 parameters. **Used by the tool** | Public EEG of Temple University Hospital, without labels |
| `chiku_2.5m.pt` | Larger Chiku encoder, 2,506,240 parameters. For comparison | The same |
| `decision_model.npz` | Linear readouts of the EEG, linear model of the answers and EEG scores, calibration | Diagnoses of 1,058 patients of IHBAS and MAX |
| `decision_card.json` | What was found in the study for each hospital and outcome | The same |

The small encoder was trained by distillation: it learned to reproduce the output of a Chiku with 8.5 million parameters, which had been pretrained on the same public recordings by predicting the band power of hidden seconds.

The encoders are frozen: no hospital recording was used to train them. The decision files hold weights, averages, shares and percentiles, and no row of any patient.

## Intended use

Research on decision support for people who have had episodes that may be epilepsy or a condition that resembles it. The next step is a prospective study in which clinicians keep the decision.

**Not intended for** clinical decisions, ruling out epilepsy, finding epileptic discharges, classifying seizure types, monitoring treatment, or people without episodes.

## Performance

Among patients who received an answer (about 70%), with the whole recording:

| Hospital | Sensitivity | Specificity | Epilepsy when "towards" | Epilepsy when "away" |
| --- | --- | --- | --- | --- |
| IHBAS | 88% | 90% | 98% | 40% |
| MAX | 80% | 85% | 93% | 36% |

These shares depend on how common epilepsy is. It was present in 83% of the study patients at IHBAS and 69% at MAX.

Speed on one core of a laptop processor: 0.40 seconds from opening the file to all EEG measures, and 3 milliseconds for ten seconds of EEG in the encoder. Peak memory was about 1.5 GB.

The tool was first built with the 2.5M encoder. In the same patients the 122K one differed from it by -0.002 (-0.006 to 0.002) in AUC with the whole recording and -0.001 (-0.009 to 0.006) with ten seconds.

## What the decision rests on

- Above all theta activity (4-8 Hz) and the relations between sites, with the frontal region leading, spread evenly through the recording. Beta activity and the overall strength of the signal matter as well.
- Not on the shape of waveforms. With every waveform destroyed and the rhythms kept, the AUC of Chiku was 0.707 against 0.704.

## Limits

1. **No test on new patients.** All results are retrospective, and the eight questions and the size of the encoder were settled after all patients had been seen.
2. **The histories may be too clear.** They were written by clinicians who often knew the diagnosis.
3. **The reference is the clinical diagnosis.** Few patients had it confirmed by video EEG.
4. **"Away" does not mean no epilepsy.** Stated chances are too low at the lower end, so the display is limited to about 30% to 98%.
5. **The gain from the EEG is uneven.** It was 0.075 in patients with reported discharges, and 0.009 (-0.013 to 0.031) in those without.
6. **First episodes are harder.** When the first episode lay within a year, the AUC was 0.853 at IHBAS and 0.751 at MAX with all questions and the EEG.
7. **The external test is not a clean confirmation.** In the third centre the two diagnoses were recorded at different times. Among patients with similar dates the AUC was 0.609 (0.432-0.768). With ten seconds of EEG it was 0.691 for all patients there, against 0.759 with the larger encoder. The difference could be chance (-0.165 to 0.033).
8. **A new hospital needs its own calibration.** The cut-offs did not transfer to the third centre.
9. **Slowing is not specific to epilepsy.** Conditions or drugs that slow the background could mislead the tool.
10. **Classical EEG measures do about as well as Chiku.** With ten seconds of EEG, Chiku was better than the same network without training and than SME, but a lead over band power or the background panel was not established.
