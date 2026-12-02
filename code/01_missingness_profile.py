#!/usr/bin/env python3
"""
FluSight missingness profile  (step 1 of "Missingness-aware ensemble forecasting:
combining 146 influenza models when submissions are missing not at random")
Selorm Buaka

What it does
  1. Scans every model-output file in the CDC FluSight Forecast Hub and records which
     model submitted which forecast round (reference_date) and for which locations.
  2. Builds the model x round submission matrix for the main target ("wk inc flu hosp").
  3. Describes the missingness:
       - overall and by season; designated (ensemble-eligible) models vs all models
       - entry / exit versus intermittent skips inside a model's active period
       - submission rate by epidemic phase (growth, peak, decline, low) and holiday weeks
       - persistence: P(submit now | submitted last round) vs P(submit now | skipped)
       - logistic regression of submission (inside active periods) on phase, holidays,
         lagged submission and season, with model fixed effects and model-clustered SEs
       - location coverage (which states models leave out) -> table for QGIS maps
  4. Writes tables (CSV) and figures (PNG).

Usage
  python 01_missingness_profile.py --hub /path/to/FluSight-forecast-hub --out /path/to/results
"""
import argparse, glob, os, re, sys, time
import numpy as np
import pandas as pd

TARGET = "wk inc flu hosp"

def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

def season_of(d):
    """Influenza season label: Aug-Jul, e.g. 2024-10-05 -> '2024-25'."""
    y = d.year if d.month >= 8 else d.year - 1
    return f"{y}-{str(y + 1)[2:]}"

# ---------------------------------------------------------------- 1. scan the hub
def scan_one(f):
    """Read one model-output file -> (per-location summary or None, error or None). Runs in a worker process."""
    model = os.path.basename(os.path.dirname(f))
    m = re.match(r"(\d{4}-\d{2}-\d{2})", os.path.basename(f))
    if not m:
        return None, None
    try:
        cols = ["target", "location", "horizon", "output_type"]
        if f.endswith(".parquet"):
            d = pd.read_parquet(f, columns=cols)
        else:
            d = pd.read_csv(f, usecols=cols, dtype={"location": str, "target": str, "output_type": str})
    except Exception as e:
        return None, (f, str(e)[:120])
    d = d[d["target"] == TARGET]
    if d.empty:
        return None, None
    d["location"] = d["location"].astype(str).str.zfill(2)
    g = d.groupby("location").agg(n_horizon=("horizon", "nunique"),
                                  quantile=("output_type", lambda s: (s == "quantile").any())).reset_index()
    g["model"] = model
    g["reference_date"] = m.group(1)
    return g, None

def scan(hub, workers=1):
    """Scan every model-output file, in parallel across `workers` processes (one file per task)."""
    from concurrent.futures import ProcessPoolExecutor
    files = sorted(glob.glob(os.path.join(hub, "model-output", "*", "*")))
    files = [f for f in files if f.endswith((".csv", ".parquet"))]
    say(f"scanning {len(files)} model-output files with {workers} worker process(es) ...")
    t0 = time.time()
    rows, bad = [], []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = ex.map(scan_one, files, chunksize=16)
            for i, (g, e) in enumerate(results, 1):
                if g is not None: rows.append(g)
                if e is not None: bad.append(e)
                if i % 1000 == 0: say(f"  {i}/{len(files)} files")
    else:
        for i, f in enumerate(files, 1):
            g, e = scan_one(f)
            if g is not None: rows.append(g)
            if e is not None: bad.append(e)
            if i % 1000 == 0: say(f"  {i}/{len(files)} files")
    say(f"scan finished in {time.time() - t0:.1f} s with {workers} worker(s)")
    if bad:
        say(f"WARNING: {len(bad)} files could not be read (listed in unreadable_files.csv)")
    sub = pd.concat(rows, ignore_index=True)
    sub["reference_date"] = pd.to_datetime(sub["reference_date"])
    sub.loc[sub["location"] == "0U", "location"] = "US"
    return sub, pd.DataFrame(bad, columns=["file", "error"])

def read_metadata(hub):
    """designated_model (ensemble-eligible) and baseline/ensemble flags, read without a YAML library."""
    out = []
    for f in glob.glob(os.path.join(hub, "model-metadata", "*.y*ml")):
        txt = open(f, encoding="utf-8", errors="ignore").read()
        name = os.path.splitext(os.path.basename(f))[0]
        m = re.search(r"^designated_model:\s*(\S+)", txt, re.M | re.I)
        des = (m.group(1).strip().lower() == "true") if m else np.nan
        out.append({"model": name, "designated": des})
    md = pd.DataFrame(out)
    md["hub_model"] = md["model"].str.startswith("FluSight-")   # CDC/hub ensembles and baselines
    return md

# ---------------------------------------------------------------- 2. epidemic phase
def phases(hub):
    """Phase of the national epidemic at each Saturday, from observed US admissions."""
    t = pd.read_csv(os.path.join(hub, "target-data", "target-hospital-admissions.csv"), dtype={"location": str})
    t["date"] = pd.to_datetime(t["date"])
    us = t[t["location"] == "US"].sort_values("date")[["date", "value"]].reset_index(drop=True)
    us["season"] = us["date"].map(season_of)
    us["lv"] = np.log1p(us["value"])
    us["growth2"] = us["lv"] - us["lv"].shift(2)           # 2-week log growth
    peak = us.loc[us.groupby("season")["value"].idxmax(), ["season", "date"]].rename(columns={"date": "peak_date"})
    us = us.merge(peak, on="season", how="left")
    wk = (us["date"] - us["peak_date"]).dt.days / 7
    us["phase"] = np.where(wk.abs() <= 2, "peak (+/-2 wk)", np.where(wk < 0, "growth", "decline"))
    # surge week = top 15% of 2-week growth within the season (the rare-event weeks)
    us["surge"] = us["growth2"] >= us.groupby("season")["growth2"].transform(lambda g: g.quantile(0.85))
    return t, us

def holiday_flag(d):
    """Rounds whose reference week touches Thanksgiving, Christmas or New Year."""
    y = d.year
    nov1 = pd.Timestamp(y, 11, 1)
    thanks = nov1 + pd.Timedelta(days=(3 - nov1.weekday()) % 7 + 21)   # 4th Thursday
    dates = [thanks, pd.Timestamp(y, 12, 25), pd.Timestamp(y, 1, 1), pd.Timestamp(y + 1, 1, 1)]
    return any(0 <= (d - h).days <= 6 or 0 <= (h - d).days <= 1 for h in dates)

# ---------------------------------------------------------------- 3. analysis
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int,
                    default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
                    help="parallel worker processes for the file scan (default: the cores Slurm gave the job)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    T = lambda n: os.path.join(a.out, n)

    sub, bad = scan(a.hub, a.workers)
    if len(bad):
        bad.to_csv(T("unreadable_files.csv"), index=False)
    sub.to_parquet(T("submissions_model_round_location.parquet"), index=False)
    md = read_metadata(a.hub)
    tgt, us = phases(a.hub)

    rounds = np.sort(sub["reference_date"].unique())
    models = sorted(sub["model"].unique())
    say(f"{len(models)} models, {len(rounds)} rounds ({pd.Timestamp(rounds[0]).date()} to {pd.Timestamp(rounds[-1]).date()})")

    # model x round grid
    anysub = sub.groupby(["model", "reference_date"]).size().rename("n_loc").reset_index()
    grid = pd.MultiIndex.from_product([models, rounds], names=["model", "reference_date"]).to_frame(index=False)
    grid = grid.merge(anysub, how="left", on=["model", "reference_date"])
    grid["submitted"] = grid["n_loc"].notna().astype(int)
    grid["season"] = grid["reference_date"].map(season_of)
    grid = grid.merge(md, on="model", how="left")
    grid["hub_model"] = grid["hub_model"].fillna(False)

    # active period per model and season (first to last submission in that season)
    span = grid[grid.submitted == 1].groupby(["model", "season"])["reference_date"].agg(["min", "max"]).reset_index()
    grid = grid.merge(span, on=["model", "season"], how="left")
    grid["in_season_span"] = (grid["reference_date"] >= grid["min"]) & (grid["reference_date"] <= grid["max"])
    grid["status"] = np.where(grid.submitted == 1, "submitted",
                     np.where(grid["in_season_span"], "intermittent skip",
                     np.where(grid["min"].isna(), "not in this season", "before entry / after exit")))

    # phases and holidays per round
    rinfo = pd.DataFrame({"reference_date": rounds})
    rinfo = rinfo.merge(us[["date", "value", "phase", "surge", "growth2"]].rename(columns={"date": "reference_date"}),
                        how="left", on="reference_date")
    # reference_date is the Saturday the forecast is made; the latest observed week ends one week earlier
    # if the same-day row is missing, fall back to the previous Saturday
    miss = rinfo["phase"].isna()
    if miss.any():
        prev = rinfo.loc[miss, "reference_date"] - pd.Timedelta(days=7)
        fill = us.set_index("date").reindex(prev)[["value", "phase", "surge", "growth2"]].values
        rinfo.loc[miss, ["value", "phase", "surge", "growth2"]] = fill
    rinfo["holiday"] = rinfo["reference_date"].map(holiday_flag)
    rinfo["n_models"] = rinfo["reference_date"].map(grid.groupby("reference_date")["submitted"].sum())
    rinfo["n_designated"] = rinfo["reference_date"].map(
        grid[grid.designated == True].groupby("reference_date")["submitted"].sum())
    # hub-wide drops: rounds where far fewer models submitted than in the surrounding rounds
    # (e.g. a test round, or a week when the source data were not released). These are a
    # different mechanism from a team choosing to skip, so the regression is also run without them.
    rinfo = rinfo.sort_values("reference_date")
    rinfo["hub_wide_drop"] = rinfo["n_models"] < 0.6 * rinfo["n_models"].rolling(5, center=True, min_periods=1).median()
    rinfo.to_csv(T("table_rounds.csv"), index=False)
    say("hub-wide drop rounds: " + ", ".join(str(d.date()) for d in rinfo.loc[rinfo.hub_wide_drop, "reference_date"]))
    grid = grid.merge(rinfo[["reference_date", "phase", "surge", "holiday", "hub_wide_drop"]], on="reference_date", how="left")

    # lagged submission (previous round of the same model)
    grid = grid.sort_values(["model", "reference_date"])
    grid["lag_submitted"] = grid.groupby(["model", "season"])["submitted"].shift(1)   # within a season
    first4 = {s: set(np.sort(d.unique())[:4]) for s, d in grid.groupby("season")["reference_date"]}
    grid["season_start"] = [r in first4[s] for r, s in zip(grid["reference_date"], grid["season"])]

    team = grid[~grid.hub_model]                                  # teams only (no hub ensembles/baselines)

    # --- table 1: overview
    def ov(d, label):
        return {"set": label, "models": d.model.nunique(), "rounds": d.reference_date.nunique(),
                "cells": len(d), "submitted_pct": 100 * d.submitted.mean(),
                "median_rounds_per_model": d.groupby("model").submitted.sum().median()}
    t1 = [ov(team, "all team models"), ov(team[team.designated == True], "designated (ensemble-eligible)")]
    for s, d in team.groupby("season"):
        t1.append(ov(d, f"season {s}, all team models"))
    t1 = pd.DataFrame(t1); t1.to_csv(T("table1_overview.csv"), index=False)
    say("table 1\n" + t1.round(1).to_string(index=False))

    # --- table 2: where the missing cells come from
    t2 = (team.groupby(["season", "status"]).size().unstack(fill_value=0))
    t2["pct_intermittent_of_active"] = 100 * t2.get("intermittent skip", 0) / (
        t2.get("intermittent skip", 0) + t2.get("submitted", 0))
    t2.to_csv(T("table2_missing_type_by_season.csv"))
    say("table 2\n" + t2.round(1).to_string())

    # --- table 3: submission inside active periods, by phase / surge / holiday / lag
    act = team[team.in_season_span].copy()
    def rate(d, by):
        g = d.groupby(by)["submitted"].agg(["mean", "size"])
        g["se"] = np.sqrt(g["mean"] * (1 - g["mean"]) / g["size"])
        g.columns = ["submit_rate", "n_model_rounds", "se"]
        return g.reset_index()
    t3 = pd.concat([rate(act, "phase").rename(columns={"phase": "level"}).assign(factor="phase"),
                    rate(act, "surge").rename(columns={"surge": "level"}).assign(factor="surge week"),
                    rate(act, "holiday").rename(columns={"holiday": "level"}).assign(factor="holiday week"),
                    rate(act, "season_start").rename(columns={"season_start": "level"}).assign(factor="first 4 rounds of season"),
                    rate(act.dropna(subset=["lag_submitted"]), "lag_submitted")
                        .rename(columns={"lag_submitted": "level"}).assign(factor="submitted last round")],
                   ignore_index=True)[["factor", "level", "submit_rate", "se", "n_model_rounds"]]
    t3.to_csv(T("table3_submit_rate_active_periods.csv"), index=False)
    say("table 3 (inside each model's active period)\n" + t3.round(3).to_string(index=False))

    # --- table 4: logistic regression with model fixed effects, SEs clustered by model
    #     (a) all rounds; (b) excluding hub-wide drop rounds
    for tag, src in [("all_rounds", act), ("excl_hub_drops", act[~act.hub_wide_drop.astype(bool)])]:
      try:
        import statsmodels.formula.api as smf
        dd = src.dropna(subset=["lag_submitted", "phase"]).copy()
        dd["phase"] = pd.Categorical(dd["phase"], categories=["growth", "peak (+/-2 wk)", "decline"])
        dd["holiday"] = dd["holiday"].astype(int); dd["surge"] = dd["surge"].astype(int)
        dd["season_start"] = dd["season_start"].astype(int)
        keep = dd.groupby("model")["submitted"].transform(lambda s: 0 < s.mean() < 1)   # FE needs variation
        dd = dd[keep]
        fit = smf.logit("submitted ~ C(phase) + surge + holiday + season_start + lag_submitted + C(season) + C(model)",
                        data=dd).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(dd["model"])[0]},
                                     maxiter=200)
        co = pd.DataFrame({"coef": fit.params, "se": fit.bse, "p": fit.pvalues})
        co = co[~co.index.str.startswith("C(model)")]
        co["odds_ratio"] = np.exp(co["coef"])
        co["or_lo"] = np.exp(co["coef"] - 1.96 * co["se"]); co["or_hi"] = np.exp(co["coef"] + 1.96 * co["se"])
        co.to_csv(T(f"table4_logit_submission_{tag}.csv"))
        say(f"table 4 ({tag}): logistic regression, {len(dd)} model-rounds, {dd.model.nunique()} models\n"
            + co[["odds_ratio", "or_lo", "or_hi", "p"]].round(3).to_string())
      except Exception as e:
        say("table 4 skipped:", e)

    # --- table 5: location coverage (given a model submitted, which locations did it cover)
    loc = pd.read_csv(os.path.join(a.hub, "auxiliary-data", "locations.csv"), dtype={"location": str})
    sub_t = sub.merge(md[["model", "hub_model"]], on="model", how="left")
    sub_t = sub_t[sub_t["hub_model"] != True]
    mr = sub_t.groupby(["model", "reference_date"]).ngroups
    cov = sub_t.groupby("location").size().rename("model_rounds_covering").reset_index()
    cov["coverage_pct"] = 100 * cov["model_rounds_covering"] / mr
    cov = cov.merge(loc[["location", "abbreviation", "location_name", "population"]], on="location", how="left")
    cov = cov.sort_values("coverage_pct")
    cov.to_csv(T("table5_location_coverage_for_QGIS.csv"), index=False)
    say("table 5: least-covered locations\n" + cov.head(8)[["abbreviation", "coverage_pct"]].round(1).to_string(index=False))

    # --- figures
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ri = rinfo.sort_values("reference_date")
        fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True, constrained_layout=True)
        ax[0].plot(ri["reference_date"], ri["n_models"], marker="o", ms=3, lw=1.5, color="#1f5aa6", label="all models")
        ax[0].plot(ri["reference_date"], ri["n_designated"], marker="o", ms=3, lw=1.5, color="#c2571a", label="designated models")
        ax[0].set_ylabel("models submitting"); ax[0].legend(frameon=False); ax[0].grid(alpha=.3)
        ax[0].set_title("Forecasts submitted per round (top) and US weekly influenza admissions (bottom)", loc="left")
        ax[1].plot(us["date"], us["value"], color="#444", lw=1.5)
        ax[1].scatter(ri.loc[ri.surge == True, "reference_date"], ri.loc[ri.surge == True, "value"],
                      s=18, color="#b8222b", zorder=3, label="surge week (top 15% growth)")
        ax[1].set_ylabel("US admissions"); ax[1].legend(frameon=False); ax[1].grid(alpha=.3)
        ax[1].set_xlim(ri["reference_date"].min() - pd.Timedelta(days=21), ri["reference_date"].max() + pd.Timedelta(days=7))
        fig.savefig(T("fig1_submissions_and_admissions.png"), dpi=200); plt.close(fig)

        mat = team.pivot_table(index="model", columns="reference_date", values="submitted", aggfunc="max")
        mat = mat.loc[mat.idxmax(axis=1).sort_values().index]
        fig, ax = plt.subplots(figsize=(11, max(6, len(mat) * 0.07)), constrained_layout=True)
        ax.imshow(mat.values, aspect="auto", interpolation="none", cmap="Greys")
        ax.set_xticks(range(0, mat.shape[1], 8))
        ax.set_xticklabels([pd.Timestamp(c).strftime("%Y-%m") for c in mat.columns[::8]], rotation=45, ha="right")
        ax.set_yticks([]); ax.set_ylabel(f"{len(mat)} team models (sorted by first submission)")
        ax.set_title("Submission matrix: black = forecast submitted, white = missing", loc="left")
        fig.savefig(T("fig2_submission_matrix.png"), dpi=200); plt.close(fig)

        p = t3[t3.factor == "phase"].set_index("level").reindex(["growth", "peak (+/-2 wk)", "decline"])
        fig, ax = plt.subplots(figsize=(6.5, 3.8), constrained_layout=True)
        ax.bar(p.index, p["submit_rate"], yerr=1.96 * p["se"], color="#1f5aa6", capsize=3, width=0.6)
        ax.set_ylim(max(0, p["submit_rate"].min() - 0.15), 1); ax.set_ylabel("share of active models submitting")
        ax.set_title("Submission rate inside active periods, by epidemic phase", loc="left"); ax.grid(axis="y", alpha=.3)
        fig.savefig(T("fig3_submit_rate_by_phase.png"), dpi=200); plt.close(fig)
        say("figures written")
    except Exception as e:
        say("figures skipped:", e)

    grid.to_parquet(T("grid_model_round.parquet"), index=False)
    say("done; outputs in", a.out)

if __name__ == "__main__":
    main()
