"""Development / locked split of the union cohort, with clinical codes attached."""

import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from finetune2 import REPO, cohort2

pt = cohort2("union")
s = pt.center + pt.y.astype(str) + pt.study.astype(str)
_, lk = train_test_split(np.arange(len(pt)), test_size=0.30, random_state=20261227, stratify=s)
pt["lock"] = 0
pt.loc[lk, "lock"] = 1
K = (
    pd.read_csv(REPO / "data/cohort.csv", keep_default_na=False)[["rec", "pid"]]
    .rename(columns=dict(pid="p0"))
    .merge(
        pd.read_csv(REPO / "data/clinical.csv", keep_default_na=False)[["pid", "ied", "report", "naive"]],
        left_on="p0",
        right_on="pid",
    )
    .set_index("rec")
)
for v in ("ied", "report", "naive"):
    pt[v] = [next((K[v].get(r, "") for r in q if K[v].get(r, "")), "") for q in pt.recs]
f = REPO / "data/lock.csv"
assert not f.exists(), "split already fixed"
pt.drop(columns="recs").to_csv(f, index=False)
print(pt.groupby(["lock", "center", "y"]).size().unstack().to_string())
