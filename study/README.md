# Study scripts

The analyses of the paper. They are here so that every step can be read. **They cannot be run without the hospital recordings and clinical workbooks, which are not shared.** Their printed results are in [`../results`](../results).

Two inputs come from steps that are not included, because those scripts match people by name and hospital number: the lists that link recordings to patients (`data/private/link.json`, `server_matches.json`), and the list of repeat patients and archive recordings (`group.npy`, `archive.json`).

## Settings

```bash
python -m pip install -r requirements-study.txt
cp study/settings_local.example.json study/settings_local.json    # then fill in the folders
mkdir -p data/private results figures tables
cd study
```

`settings_local.json` is ignored by Git. It can hold patient numbers and must never be shared. The scripts marked *server* were run on a GPU.

## Order

| Step | Scripts |
| --- | --- |
| 1. Patients | `cohort`, `union`, `drugs`, `questions`, `lock` |
| 2. Recordings to windows | `edf`, `prep`, `lock2_features`, `healthy_prep`; *server:* `seq_prep`, `tuep_prep`, `site_prep` |
| 3. EEG descriptions | `window_embed`, `background`, `panel`, `panel10`, `sizes`, `site_feats_mac`, `sme_embed`, `sme_bands`, `healthy_t0`; *server:* `seq_embed`, `seq_windows`, `seq_short` |
| 4. Fine-tuning | `finetune`, `finetune2`; *server:* `seq_ft`, `site_ssl`, `site_ft` |
| 5. Questions and EEG together | `decision`, `decision_min`, `decision_ops`, `decision_trees`, `decision_checks`, `inner23`, `stronger`, `freetext` |
| 6. The tool | **`fit_tool`** trains the decision model in `../weights`; `clinic`, `complete`, `ablate` test it; `small` compares the two sizes of Chiku |
| 7. Third centre and people without episodes | `holdout`, `healthy`, `healthy_checks` |
| 8. Inside the model | `published`, `learned`, `brain_types`, `perturb_run`, `perturb` |
| 9. Paper | `speed`, `paper_numbers`, `paper_tables`, `tuning_table`, `figures5`; steps of adaptation: `stats`, `tables` |

The other files are shared by these: `settings`, `common`, `encoders`, `ridge_` (balanced logistic readout), `seq_core`, `site_eval` (within-hospital AUC and bootstrap), `texts`, `aggregate`, `engine2`, `final_fix`, `final_choice`, `pooled`, `compare2`, `drug_*`, `figures`, `figures3`.

`site_ssl` continues the pretraining of Chiku and also needs the training code of the [Chiku repository](https://github.com/jeetblahiri/chiku).

## Main scripts for each part of the paper

| Paper | Script |
| --- | --- |
| Tables of accuracy, groups, outcomes and parts | `paper_numbers`, `ablate`, then `paper_tables` |
| Fine-tuning tables | `tuning_table`, `tables` |
| Figures of accuracy, third centre and learned content | `figures5` |
| Figure of brain signals | `figures5` with the argument `brain5` |

## Names used in the scripts

`IHBAS` is hospital "0" and `MAX` is hospital "1". `y` is 1 for epilepsy and 0 for a mimicker. `T0` is the 122K Chiku of the tool, `S0` the 2.5M one, and `lag` the phase coupling between sites. `FO` holds five partitions of the patients into five folds, and `K` marks the 1,058 patients kept after repeats are removed.
