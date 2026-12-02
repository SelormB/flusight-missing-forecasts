#!/usr/bin/env python3
"""
FluSight step 2: does missingness hurt the ensemble?  (GPU + parallel)
Selorm Buaka

Parallel CPU : every model-output file is read by a pool of worker processes.
GPU (PyTorch): scoring of every forecast (weighted interval score, coverage), the median
               ensembles over a [cells x models x quantiles] tensor, and a block bootstrap
               with B resamples of forecast rounds done as one matrix product.

Ensembles compared, for every round x horizon x location:
  official   : FluSight-ensemble as published by CDC
  available  : median of the designated team models that submitted (what a hub does)
  filled     : the same median after filling each missing designated model with its own most
               recent earlier forecast for the same target week and location (carried forward;
               no future information is used). A first, simple correction for missing models.

Outputs: per-cell scores (parquet), summary tables by surge week, epidemic phase and the share
of active models missing, with bootstrap 95% intervals, and two figures.

Usage
  python 02_score_gpu.py --hub /path/FluSight-forecast-hub --out /path/results/02_scores \
                         [--workers 8] [--boot 10000] [--seed 100]
"""
import argparse, glob, os, re, time
import numpy as np
import pandas as pd

TARGET = "wk inc flu hosp"
LEVELS = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                   0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99])
NQ = len(LEVELS)

def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

def season_of(d):
    y = d.year if d.month >= 8 else d.year - 1
    return f"{y}-{str(y + 1)[2:]}"

# ---------------------------------------------------------------- 1. parallel read (CPU)
def read_one(f):
    model = os.path.basename(os.path.dirname(f))
    m = re.match(r"(\d{4}-\d{2}-\d{2})", os.path.basename(f))
    if not m:
        return None
    cols = ["target", "location", "horizon", "output_type", "output_type_id", "value", "target_end_date"]
    try:
        d = (pd.read_parquet(f, columns=cols) if f.endswith(".parquet")
             else pd.read_csv(f, usecols=cols, dtype={"location": str, "output_type_id": str, "target": str}))
    except Exception:
        return None
    d = d[(d["target"] == TARGET) & (d["output_type"] == "quantile")]
    if d.empty:
        return None
    d = d.assign(q=pd.to_numeric(d["output_type_id"], errors="coerce"),
                 value=pd.to_numeric(d["value"], errors="coerce"))
    d = d[d["horizon"].between(0, 3) & d["q"].notna() & d["value"].notna()]
    d["q"] = d["q"].round(3)
    d = d[d["q"].isin(np.round(LEVELS, 3))]
    if d.empty:
        return None
    d["location"] = d["location"].astype(str).str.zfill(2)
    out = d[["location", "horizon", "target_end_date", "q", "value"]].copy()
    out["model"] = model
    out["reference_date"] = m.group(1)
    out["target_end_date"] = out["target_end_date"].astype(str).str[:10]
    out["horizon"] = out["horizon"].astype("int8"); out["value"] = out["value"].astype("float32")
    return out

def read_all(hub, workers):
    from concurrent.futures import ProcessPoolExecutor
    files = sorted(f for f in glob.glob(os.path.join(hub, "model-output", "*", "*"))
                   if f.endswith((".csv", ".parquet")))
    say(f"reading {len(files)} files with {workers} worker process(es) ...")
    t0 = time.time()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = [p for p in ex.map(read_one, files, chunksize=16) if p is not None]
    else:
        parts = [p for p in map(read_one, files) if p is not None]
    fc = pd.concat(parts, ignore_index=True)
    say(f"read {len(fc):,} quantile rows in {time.time() - t0:.1f} s")
    return fc

def designated(hub):
    out = {}
    for f in glob.glob(os.path.join(hub, "model-metadata", "*.y*ml")):
        txt = open(f, encoding="utf-8", errors="ignore").read()
        m = re.search(r"^designated_model:\s*(\S+)", txt, re.M | re.I)
        out[os.path.splitext(os.path.basename(f))[0]] = bool(m and m.group(1).strip().lower() == "true")
    return out

# ---------------------------------------------------------------- 2. tensors
def to_tensor(fc):
    """Wide table: one row per forecast (model, round, horizon, location) with all 23 quantiles."""
    w = fc.pivot_table(index=["model", "reference_date", "horizon", "location", "target_end_date"],
                       columns="q", values="value", aggfunc="first")
    w = w.reindex(columns=np.round(LEVELS, 3))
    w = w.dropna()                                      # keep forecasts with the full quantile set
    vals = np.sort(w.values.astype("float32"), axis=1)  # enforce monotone quantiles
    return w.index.to_frame(index=False), vals

def wis_cov(torch, Q, y, lv):
    """Weighted interval score via the quantile (pinball) form, and 50/80/95% coverage.
       Q: [n, 23] quantiles, y: [n] observations."""
    diff = y[:, None] - Q
    pin = torch.maximum(lv * diff, (lv - 1) * diff)
    wis = 2 * pin.mean(dim=1)
    def cov(lo, hi):
        return ((y >= Q[:, lo]) & (y <= Q[:, hi])).float()
    i = {round(float(v), 3): k for k, v in enumerate(lv.cpu().numpy())}
    return wis, cov(i[0.25], i[0.75]), cov(i[0.1], i[0.9]), cov(i[0.025], i[0.975])

# ---------------------------------------------------------------- 3. main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=100)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    T = lambda n: os.path.join(a.out, n)

    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    say("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "(no GPU found -- running on CPU)")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    lv = torch.tensor(LEVELS, dtype=torch.float32, device=dev)

    fc = read_all(a.hub, a.workers)
    des = designated(a.hub)
    idx, vals = to_tensor(fc); del fc
    say(f"{len(idx):,} complete forecasts (23 quantiles each)")

    # observed values (latest available data)
    t = pd.read_csv(os.path.join(a.hub, "target-data", "target-hospital-admissions.csv"), dtype={"location": str})
    t["location"] = t["location"].str.zfill(2).replace({"US": "US"})
    t.loc[t["location"] == "0U", "location"] = "US"
    truth = t.set_index(["location", "date"])["value"]
    idx.loc[idx["location"] == "0U", "location"] = "US"
    y_all = truth.reindex(list(zip(idx["location"], idx["target_end_date"]))).values.astype("float32")
    ok = ~np.isnan(y_all)
    idx, vals, y_all = idx[ok].reset_index(drop=True), vals[ok], y_all[ok]
    say(f"{len(idx):,} forecasts with an observed outcome")

    # cells and model slots
    idx["cell"] = idx.groupby(["reference_date", "horizon", "location"]).ngroup()
    cells = (idx[["cell", "reference_date", "horizon", "location", "target_end_date"]]
             .drop_duplicates("cell").sort_values("cell").reset_index(drop=True))
    team = sorted(m for m in idx["model"].unique() if des.get(m, False) and not m.startswith("FluSight-"))
    say(f"{len(cells):,} cells (round x horizon x location); {len(team)} designated team models")
    slot = {m: k for k, m in enumerate(team)}

    # dense tensor [cells, models, 23] with NaN where a model is missing
    C, M = len(cells), len(team)
    X = np.full((C, M, NQ), np.nan, dtype="float32")
    sel = idx["model"].isin(team).values
    X[idx.loc[sel, "cell"].values, idx.loc[sel, "model"].map(slot).values] = vals[sel]

    # fill: a missing model takes its most recent earlier forecast for the same target week and
    # location (from an earlier round, longer horizon). Only past rounds are used.
    # vectorised with an as-of join: for every (missing cell, model) find the latest forecast by
    # that model for the same location and target week made in a strictly earlier round
    have = idx.loc[sel, ["model", "location", "target_end_date", "reference_date"]].copy()
    have["row"] = np.where(sel)[0]
    have["rd"] = pd.to_datetime(have["reference_date"])
    cc, mm = np.where(np.isnan(X[:, :, 0]))                      # missing (cell, model) pairs
    need = cells.iloc[cc][["cell", "location", "target_end_date", "reference_date"]].reset_index(drop=True)
    need["model"] = np.array(team)[mm]; need["k"] = mm
    need["rd"] = pd.to_datetime(need["reference_date"])
    need = need.sort_values("rd"); have = have.sort_values("rd")
    hit = pd.merge_asof(need, have[["rd", "model", "location", "target_end_date", "row"]], on="rd",
                        by=["model", "location", "target_end_date"], allow_exact_matches=False,
                        direction="backward").dropna(subset=["row"])
    Xf = X.copy()
    Xf[hit["cell"].values, hit["k"].values] = vals[hit["row"].values.astype(int)]
    filled = len(hit)
    say(f"filled {filled:,} missing model-cells with the model's own earlier forecast")

    # ---- GPU: ensembles and scores
    tg = time.time()
    Xt = torch.tensor(X, device=dev); Xft = torch.tensor(Xf, device=dev)
    ens_av = torch.nanmedian(Xt, dim=1).values
    ens_fl = torch.nanmedian(Xft, dim=1).values
    n_av = (~torch.isnan(Xt[:, :, 0])).sum(1)
    n_fl = (~torch.isnan(Xft[:, :, 0])).sum(1)
    y = torch.tensor(truth.reindex(list(zip(cells["location"], cells["target_end_date"]))).values.astype("float32"),
                     device=dev)
    res = {}
    for name, E in [("available", ens_av), ("filled", ens_fl)]:
        E = torch.sort(E, dim=1).values
        w, c50, c80, c95 = wis_cov(torch, E, y, lv)
        res[name] = (w, c50, c80, c95)
    # official FluSight ensemble
    off = idx[idx["model"] == "FluSight-ensemble"]
    O = torch.full((C, NQ), float("nan"), device=dev)
    O[torch.tensor(off["cell"].values, device=dev)] = torch.tensor(vals[off.index.values], device=dev)
    w, c50, c80, c95 = wis_cov(torch, torch.nan_to_num(O), y, lv)
    has_off = ~torch.isnan(O[:, 0])
    res["official"] = tuple(torch.where(has_off, v, torch.full_like(v, float("nan"))) for v in (w, c50, c80, c95))
    if dev.type == "cuda": torch.cuda.synchronize()
    say(f"GPU scoring and ensembles done in {time.time() - tg:.2f} s")

    sc = cells.copy()
    sc["n_available"] = n_av.cpu().numpy(); sc["n_filled"] = n_fl.cpu().numpy()
    for name, (w, c50, c80, c95) in res.items():
        sc[f"wis_{name}"] = w.cpu().numpy(); sc[f"cov50_{name}"] = c50.cpu().numpy()
        sc[f"cov80_{name}"] = c80.cpu().numpy(); sc[f"cov95_{name}"] = c95.cpu().numpy()
    sc = sc[sc["n_available"] > 0].reset_index(drop=True)

    # ---- round-level context: surge, phase, share of active designated models missing
    us = t[t["location"] == "US"].copy(); us["date"] = pd.to_datetime(us["date"]); us = us.sort_values("date")
    us["season"] = us["date"].map(season_of)
    us["g2"] = np.log1p(us["value"]) - np.log1p(us["value"]).shift(2)
    pk = us.loc[us.groupby("season")["value"].idxmax(), ["season", "date"]].rename(columns={"date": "peak"})
    us = us.merge(pk, on="season")
    wk = (us["date"] - us["peak"]).dt.days / 7
    us["phase"] = np.where(wk.abs() <= 2, "peak", np.where(wk < 0, "growth", "decline"))
    us["surge"] = us["g2"] >= us.groupby("season")["g2"].transform(lambda g: g.quantile(0.85))
    sc["rd"] = pd.to_datetime(sc["reference_date"])
    sc = sc.merge(us[["date", "phase", "surge"]].rename(columns={"date": "rd"}), on="rd", how="left")
    sub = idx[idx["model"].isin(team)][["model", "reference_date"]].drop_duplicates()
    sub["season"] = pd.to_datetime(sub["reference_date"]).map(season_of)
    span = sub.groupby(["model", "season"])["reference_date"].agg(["min", "max"]).reset_index()
    rounds = pd.DataFrame({"reference_date": sorted(sc["reference_date"].unique())})
    rounds["season"] = pd.to_datetime(rounds["reference_date"]).map(season_of)
    act = rounds.merge(span, on="season")
    act = act[(act["reference_date"] >= act["min"]) & (act["reference_date"] <= act["max"])]
    act = act.merge(sub.assign(s=1), on=["model", "reference_date"], how="left").fillna({"s": 0})
    miss = act.groupby("reference_date").agg(active=("model", "size"), submitted=("s", "sum")).reset_index()
    miss["share_missing"] = 1 - miss["submitted"] / miss["active"]
    sc = sc.merge(miss[["reference_date", "share_missing"]], on="reference_date", how="left")
    cut = sc.drop_duplicates("reference_date")["share_missing"].quantile([1 / 3, 2 / 3]).values
    sc["missing_tertile"] = pd.cut(sc["share_missing"], [-1, cut[0], cut[1], 2],
                                   labels=["low missing", "middle", "high missing"])
    sc.drop(columns="rd").to_parquet(T("scores_by_cell.parquet"), index=False)

    # ---- GPU block bootstrap over forecast rounds (all groups and metrics at once)
    tb = time.time()
    rid = pd.factorize(sc["reference_date"])[0]; R = rid.max() + 1
    groups = {"all weeks": np.ones(len(sc), bool)}
    for col in ["surge", "phase", "missing_tertile"]:
        for lvl in sc[col].dropna().unique():
            groups[f"{col}={lvl}"] = (sc[col] == lvl).values
    metrics = [f"{m}_{e}" for m in ["wis", "cov50", "cov80", "cov95"] for e in ["official", "available", "filled"]]
    keep = sc[[f"wis_{e}" for e in ["official", "available", "filled"]]].notna().all(axis=1).values
    rows = []
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    W = torch.multinomial(torch.full((R,), 1.0 / R, device=dev), R * a.boot, replacement=True,
                          generator=gen).view(a.boot, R)
    Wc = torch.zeros(a.boot, R, device=dev).scatter_add_(1, W, torch.ones_like(W, dtype=torch.float32))  # B x R counts
    for gname, gm in groups.items():
        m = gm & keep
        if m.sum() < 20:
            continue
        S = np.zeros((R, len(metrics) + 1), dtype="float32")
        np.add.at(S[:, :-1], rid[m], sc.loc[m, metrics].values.astype("float32"))
        np.add.at(S[:, -1], rid[m], 1.0)
        St = torch.tensor(S, device=dev)
        Bs = Wc @ St                                     # B x (metrics + 1): resampled sums
        means = Bs[:, :-1] / Bs[:, -1:].clamp(min=1)
        point = St[:, :-1].sum(0) / St[:, -1].sum()
        # differences: filled - available and available - official (WIS; negative = better)
        def ci(v):
            return torch.quantile(v, torch.tensor([0.025, 0.975], device=dev)).cpu().numpy()
        for j, mt in enumerate(metrics):
            lo, hi = ci(means[:, j])
            rows.append({"group": gname, "metric": mt, "estimate": float(point[j]), "lo": lo, "hi": hi,
                         "n_cells": int(m.sum())})
        for a_, b_ in [("filled", "available"), ("available", "official"), ("filled", "official")]:
            ja, jb = metrics.index(f"wis_{a_}"), metrics.index(f"wis_{b_}")
            lo, hi = ci(means[:, ja] - means[:, jb])
            rows.append({"group": gname, "metric": f"wis_{a_}_minus_{b_}",
                         "estimate": float(point[ja] - point[jb]), "lo": lo, "hi": hi, "n_cells": int(m.sum())})
    if dev.type == "cuda": torch.cuda.synchronize()
    say(f"GPU bootstrap: {a.boot:,} resamples x {len(groups)} groups in {time.time() - tb:.2f} s")
    tab = pd.DataFrame(rows)
    tab.to_csv(T("table6_ensemble_scores_bootstrap.csv"), index=False)

    show = tab[tab["metric"].isin(["wis_official", "wis_available", "wis_filled",
                                   "cov95_official", "cov95_available", "cov95_filled",
                                   "wis_filled_minus_available"])]
    piv = show.pivot_table(index="group", columns="metric", values="estimate")
    say("summary (WIS: lower is better; 95% coverage should be near 0.95)\n" + piv.round(3).to_string())

    # ---- figures
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        g = [k for k in ["missing_tertile=low missing", "missing_tertile=middle", "missing_tertile=high missing",
                         "surge=False", "surge=True"] if k in set(tab["group"])]
        d = tab[(tab["metric"] == "cov95_available") & tab["group"].isin(g)].set_index("group").reindex(g)
        e = tab[(tab["metric"] == "cov95_filled") & tab["group"].isin(g)].set_index("group").reindex(g)
        x = np.arange(len(g))
        fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
        for off_, dd, lab, col in [(-0.18, d, "median of available models", "#1f5aa6"),
                                   (0.18, e, "median after filling missing models", "#c2571a")]:
            ax.errorbar(x + off_, dd["estimate"], yerr=[dd["estimate"] - dd["lo"], dd["hi"] - dd["estimate"]],
                        fmt="o", color=col, capsize=3, label=lab)
        ax.axhline(0.95, color="#444", lw=1, ls="--")
        ax.set_xticks(x); ax.set_xticklabels([s.split("=")[1] for s in g])
        ax.set_ylabel("95% interval coverage"); ax.legend(frameon=False, loc="lower left"); ax.grid(axis="y", alpha=.3)
        ax.set_title("Ensemble 95% coverage by share of models missing and by surge week", loc="left")
        fig.savefig(T("fig4_coverage_by_missingness.png"), dpi=200); plt.close(fig)
        say("figure written")
    except Exception as ex:
        say("figure skipped:", ex)
    say("done; outputs in", a.out)

if __name__ == "__main__":
    main()
