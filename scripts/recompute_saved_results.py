#!/usr/bin/env python3
"""Recompute the sensitivity checks E02 to E05 from the result tables saved in this repo.
Reads saved tables only. It does not rerun the estimator or the delivery replay.
Usage, from the repo root: python scripts/recompute_saved_results.py . evidence/revision_sensitivity_checks
Checked at repo commit bb6e524. Source: GNSS-aided. A recording passes only if all 3 seeds pass."""
import sys
from pathlib import Path
import pandas as pd

repo, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
E = repo / "evidence"
COND = ["degraded", "practical", "ideal"]

def allseeds(df, keys, col):
    g = df.groupby(keys)
    assert (g["seed"].nunique() == 3).all() and (g.size() == 3).all(), "expected 3 seeds"
    return g[col].all()

def show(name, df):
    df.to_csv(out / f"{name}.csv", index=False)
    print(f"\n== {name}\n{df.to_string(index=False)}")

# E02 and E03: warning task by margin
w = pd.read_csv(E / "revision_final_checks_snapshot/warning_per_seed.csv").query("source == 'gnss_aided'").copy()
w["no_late"] = (w.late == 0) & (w.absent == 0)
w["pct"] = 100 * w.outside_buffer / w.negative_exposure
a = w[w.warning_policy == "age_expanded"].copy()
base = allseeds(a.assign(q=a.qualified.astype(bool)), ["sequence", "condition"], "q")
rows = []
for lim in [0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, None]:
    ok = a.no_late if lim is None else a.no_late & (a.pct <= lim)
    p = allseeds(a.assign(q=ok), ["sequence", "condition"], "q").unstack()
    if lim == 0:
        assert (p.stack().sort_index() == base.sort_index()).all(), "limit 0 must equal the saved label"
    rows.append({"limit_pct": "late/missed only" if lim is None else lim, **{c: int(p[c].sum()) for c in COND},
                 "recovered": int((~p.degraded & p.ideal).sum()), "worse": int((p.degraded & ~p.ideal).sum())})
show("E02_unnecessary_warning_limit", pd.DataFrame(rows))
d = a[(a.condition == "degraded")].groupby("sequence").agg(late=("late", "sum"), missed=("absent", "sum"),
      unnecessary=("outside_buffer", "sum"), pct_max_seed=("pct", "max"),
      checks=("negative_exposure", "sum")).reset_index()
d["pct_all_seeds"] = 100 * d.unnecessary / d.checks
show("E02_degraded_by_recording", d)

def tally(p, name):
    return {"setup": name, **{c: int(p[c].sum()) for c in COND}, "recovered": int((~p.degraded & p.ideal).sum()),
            "recovered_names": " ".join(p.index[~p.degraded & p.ideal])}
rows = [tally(allseeds(g.assign(q=g.qualified.astype(bool)), ["sequence", "condition"], "q").unstack(), "hold, " + n)
        for n, g in w.groupby("warning_policy")]
pol = pd.read_csv(E / "revision_task_comparison_snapshot/policy_per_seed.csv").query("policy == 'buffered_alert'").copy()
print("receivers:", sorted(pol.receiver.unique()), "methods:", sorted(pol.method.unique()))
pol = pol[pol.method.str.startswith("fixed_")].copy()
pol["rate"] = pol.method.str.replace("fixed_", "").astype(int)
gp = allseeds(pol.assign(q=pol.qualified.astype(bool)), ["receiver", "rate", "delay_ms", "sequence"], "q")
KEY = {"degraded": (2, 200), "practical": (5, 50), "ideal": (10, 0)}
for r in sorted(pol.receiver.unique()):
    p = pd.DataFrame({c: gp.loc[(r, *k)] for c, k in KEY.items()})
    rows.append(tally(p, f"policy table, receiver={r}"))
show("E03_receiver_and_margin", pd.DataFrame(rows))
grid = gp.groupby(level=[0, 1, 2]).sum().unstack("delay_ms").reset_index(); grid.columns = [str(c) for c in grid.columns]
show("E03_rate_delay_grid", grid)
names = gp[gp].reset_index().groupby(["receiver", "rate", "delay_ms"]).sequence.apply(" ".join).reset_index()
show("E03_passing_names", names)

# E04 and E05: state contracts, practical delivery
s = pd.read_csv(E / "revision_task_comparison_snapshot/legacy_state_per_seed.csv")
rows = []
for t in [.5, .6, .7, .75, .8, .85, .9, .95]:
    ok = (s.joint_satisfaction >= t) & (s.observable_fraction >= .95)
    p = allseeds(s.assign(q=ok), ["condition", "service", "sequence"], "q")
    r = {"threshold": t, **{c: int(p.loc[c].sum()) for c in COND}}
    r.update({f"practical_{k}": int(v) for k, v in p.loc["practical"].groupby(level=0).sum().items()})
    b = p.unstack("condition"); r["recovered"] = int((~b.degraded & b.ideal).sum()); rows.append(r)
show("E04_threshold", pd.DataFrame(rows))
m = s[s.condition == "practical"].groupby(["sequence", "service"]).agg(joint_mean=("joint_satisfaction", "mean"),
    joint_min=("joint_satisfaction", "min"), longest_mean_s=("max_failure_episode_s", "mean"),
    longest_max_s=("max_failure_episode_s", "max"), n=("seed", "nunique")).reset_index()
m["passes_80"] = m.joint_min >= .8
show("E05_longest_failure_all", m)
show("E05_passing_but_long", m[m.passes_80].sort_values("longest_mean_s", ascending=False).head(10))
