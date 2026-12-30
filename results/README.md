# Summary results

Printed output and tables of the study scripts. They hold group results only.

| Paper | Files |
| --- | --- |
| Accuracy, groups, outcomes, calibration | `paper_numbers.txt`, `complete.txt`, `clinic.txt`, `clinic_coverage.csv` |
| Third centre | `holdout.txt` |
| People without episodes | `healthy.txt`, `healthy_checks.txt` |
| What the model has learned | `learned.txt`, `learned.csv` |
| Where, which rhythms, waveforms destroyed | `perturb.txt`, `perturb.csv`, `sites.csv` |
| Brain signals and seizure types | `brain_types.txt`, `brain_types.csv` |
| Effect of each part | `ablate.txt`, `ablate.csv`, `stronger.txt`, `stronger.csv`, `panel10.txt` |
| Fine-tuning | `tuning.txt`, `site_eval.txt`, `site.csv`; smallest model: `auc.csv`, `differences.csv` |
| Choice of questions and checks | `decision.txt`, `decision_min.txt`, `decision_ops.txt`, `decision_checks.txt`, `decision_trees.txt` |
| Speed and size | `speed.txt` |

**One result is known to be wrong.** The two "tree" lines of `decision_checks.txt` (0.873 with EEG, 0.845 without) are too high, because the trees recognised the value that replaces a missing answer. `decision_trees.txt` holds the corrected result, 0.837 with EEG.
