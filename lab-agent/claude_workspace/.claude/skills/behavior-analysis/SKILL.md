---
name: behavior-analysis
description: Analyse VFT behavior sessions (bouts, error rate, licks, rewards, learning curves, failures) from the behavior Feather file. Use for any behavioral performance question.
---

# Behavior analysis

1. `describe_source(source="behavior")` once to check the columns you need.
2. Load only the needed columns with PyArrow in `run_python` (the file is large):

```python
import json, numpy as np, pandas as pd, pyarrow.feather as feather
cols = ["Mouse_ID", "Date", "Version", "Protocol", "Probas", "Session Dur", "Correct Bouts", "Error Bouts"]
df = feather.read_table("/mnt/data/0", columns=cols).to_pandas()   # use the sandbox_path from list_sources
df["Mouse_ID"] = df["Mouse_ID"].astype(str)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df[~df["Mouse_ID"].isin(["000", "001", "VF000", "VF001"])]
# one session per mouse/day = last version
df = df.sort_values(["Mouse_ID", "Date", "Version"]).groupby(["Mouse_ID", "Date"], as_index=False).last()

def mask(value):
    if value is None:
        return np.zeros(0, bool)
    return np.asarray(value, dtype=bool).ravel()

def counts(row):
    c, e = mask(row["Correct Bouts"]), mask(row["Error Bouts"])
    n = max(len(c), len(e))
    c = np.pad(c, (0, n - len(c))); e = np.pad(e, (0, n - len(e)))
    return pd.Series({"correct": int(c.sum()), "valid": int((c | e).sum())})

df[["correct", "valid"]] = df.apply(counts, axis=1)
df["error_rate"] = np.where(df["valid"] > 0, 1 - df["correct"] / df["valid"], np.nan)
df["minutes"] = df["Session Dur"] / 60
df["valid_per_min"] = df["valid"] / df["minutes"].where(df["minutes"] > 0)
```

3. Filter by protocol (`Protocol == 3` for Task) and condition (`Probas`) as asked; say which filters you applied.
4. Learning curves: x = session index per mouse (or days in experiment), y = metric; one line per mouse plus mean ± SEM across mice.
5. Report n mice / n sessions and the formula used (error rate = 1 − correct / valid).

Consecutive failures: keep valid bouts (correct + error), Task sessions with ≥ 50 correct bouts. Failures and rewards per bout come from `compute_failures` / `count_reward_per_bout` in `current-dashboard:dashboard/plots/behavior.py`; read them before reproducing the logic.
