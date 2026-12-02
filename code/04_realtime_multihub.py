#!/usr/bin/env python3
"""
Step 4 (GPU + parallel): does the surge fix hold up (a) with the data as they were known at the
time, and (b) for COVID-19 and RSV?  Also gives a bootstrap interval for the coverage difference.
Selorm Buaka

For one hub (flu, covid or rsv):
  - official hub ensemble (FluSight-ensemble / CovidHub-ensemble / RSVHub-ensemble)
  - real-time interval rescaling q' = median + s (q - median), s chosen (minimum WIS) separately for
    "growing" and "not growing" cells from earlier rounds only, under two protocols:
        final   : growth and training outcomes from the final, revised data (as in step 3)
        vintage : growth and training outcomes from the data version available at the time of
                  each round (latest as_of on or before the forecast date) -- truly real time
  - every protocol is scored against the final data (what actually happened)
  - block bootstrap over rounds on the GPU: WIS, 95% coverage, % change in WIS, and the
    DIFFERENCE in coverage (widened - official) with its 95% interval

Factor grid (--smin; the job script passes its first argument, e.g. `sbatch 04_realtime_multihub.sh 1.0`):
  0.40 (default)  rescaling: s in 0.40-3.00, intervals may be narrowed or widened
  1.00            widening only: s in 1.00-3.00, intervals can only get wider; outputs go to OUT_widen_only

Usage
  python 04_realtime_multihub.py --hub HUBDIR --disease flu|covid|rsv --cache CACHE.parquet --out OUT [--smin 1.0]
"""
import argparse, os, time
import numpy as np
import pandas as pd
from flu_common import LEVELS, NQ, IQ, say, season_of, load_forecasts, wide

HUBS = {
    "flu":   {"target": "wk inc flu hosp",   "ensemble": "FluSight-ensemble", "ts": "time-series.csv"},
    "covid": {"target": "wk inc covid hosp", "ensemble": "CovidHub-ensemble", "ts": "time-series.parquet"},
    "rsv":   {"target": "wk inc rsv hosp",   "ensemble": "RSVHub-ensemble",   "ts": "time-series.parquet"},
}
GROW_THR = 0.10
S_GRID = np.round(np.arange(0.40, 3.001, 0.05), 2)
MIN_TRAIN = 200


def load_vintages(hub, cfg):
    f = os.path.join(hub, "target-data", cfg["ts"])
    ts = pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f, dtype={"location": str})
    ts = ts[ts["target"] == cfg["target"]].copy()
    ts["location"] = ts["location"].astype(str).str.zfill(2).replace({"0U": "US"})
    for c in ["as_of", "target_end_date"]:
        ts[c] = pd.to_datetime(ts[c]).dt.strftime("%Y-%m-%d")
    ts = ts[["as_of", "location", "target_end_date", "observation"]].dropna()
    return ts.drop_duplicates(["as_of", "location", "target_end_date"], keep="last")   # a few repeated rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", required=True); ap.add_argument("--disease", required=True, choices=list(HUBS))
    ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    ap.add_argument("--boot", type=int, default=10000); ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--smin", type=float, default=float(os.environ.get("GRID_MIN", "0.40")),
                    help="smallest scaling factor: 0.40 = rescaling (default), 1.0 = widening only")
    a = ap.parse_args()
    global S_GRID
    S_GRID = np.round(np.arange(a.smin, 3.001, 0.05), 2)
    if a.smin >= 1.0:
        a.out = a.out.rstrip("/") + "_widen_only"
    say(f"[{a.disease}] factor grid {S_GRID[0]:.2f}-{S_GRID[-1]:.2f} ({len(S_GRID)} values): "
        + ("widening only" if a.smin >= 1.0 else "rescaling (narrowing allowed)"))
    cfg = HUBS[a.disease]
    os.makedirs(a.out, exist_ok=True); T = lambda n: os.path.join(a.out, f"{a.disease}_{n}")

    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    say(f"[{a.disease}] device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "(no GPU -- CPU)")
    torch.manual_seed(a.seed)
    lv = torch.tensor(LEVELS, dtype=torch.float32, device=dev)
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)

    # ---------------------------------------------------------------- data
    fc = load_forecasts(a.hub, a.cache, a.workers, target=cfg["target"])
    fc = fc[fc["model"] == cfg["ensemble"]]                     # only the official ensemble is needed here
    idx, vals = wide(fc); del fc
    vt = load_vintages(a.hub, cfg)
    asofs = np.array(sorted(vt["as_of"].unique()))
    final = vt[vt["as_of"] == asofs[-1]].set_index(["location", "target_end_date"])["observation"]
    say(f"[{a.disease}] {len(asofs)} data versions ({asofs[0]} to {asofs[-1]}); final = {asofs[-1]}")
    y = final.reindex(list(zip(idx["location"], idx["target_end_date"]))).values.astype("float32")
    ok = ~np.isnan(y)
    cells, vals, y = idx[ok].reset_index(drop=True), vals[ok], y[ok]
    NC = len(cells)
    say(f"[{a.disease}] {NC:,} official-ensemble forecasts with a final observed value")

    # national surge flag (descriptive grouping only, from final data)
    us = final.reset_index(); us = us[us["location"] == "US"].sort_values("target_end_date")
    us["d"] = pd.to_datetime(us["target_end_date"]); us["season"] = us["d"].map(season_of)
    us["g2"] = np.log1p(us["observation"]) - np.log1p(us["observation"]).shift(2)
    us["surge"] = us["g2"] >= us.groupby("season")["g2"].transform(lambda g: g.quantile(0.85))
    cells["surge"] = cells["reference_date"].map(dict(zip(us["target_end_date"], us["surge"]))).fillna(False).astype(bool)

    # growth before the forecast date: final data, and the version available at the time
    rd = pd.to_datetime(cells["reference_date"])
    k1 = list(zip(cells["location"], (rd - pd.Timedelta(days=7)).dt.strftime("%Y-%m-%d")))
    k3 = list(zip(cells["location"], (rd - pd.Timedelta(days=21)).dt.strftime("%Y-%m-%d")))
    lf = np.log1p(final)
    cells["g_final"] = lf.reindex(k1).values - lf.reindex(k3).values
    rounds = sorted(cells["reference_date"].unique())
    asof_of = {r: (asofs[asofs <= r][-1] if (asofs <= r).any() else None) for r in rounds}
    vint = {v: np.log1p(g.set_index(["location", "target_end_date"])["observation"])
            for v, g in vt[vt["as_of"].isin([x for x in asof_of.values() if x])].groupby("as_of")}
    g_v = np.full(NC, np.nan)
    for r in rounds:
        v = asof_of[r]
        if v is None:
            continue
        m = (cells["reference_date"] == r).values
        s = vint[v]
        g_v[m] = s.reindex([k1[i] for i in np.where(m)[0]]).values - s.reindex([k3[i] for i in np.where(m)[0]]).values
    cells["g_vintage"] = g_v
    valid = ~np.isnan(cells["g_final"].values) & ~np.isnan(cells["g_vintage"].values)
    say(f"[{a.disease}] {valid.sum():,} cells have growth from both the final and the then-current data")

    # ---------------------------------------------------------------- GPU: WIS for every factor vs FINAL data
    O = torch.tensor(vals, device=dev); Y = torch.tensor(y, device=dev)
    S = torch.tensor(S_GRID, dtype=torch.float32, device=dev)
    med = O[:, IQ[0.5]][:, None, None]

    def grid_scores(Oc, Yc):
        Ow = med_of(Oc) + S[None, :, None] * (Oc[:, None, :] - med_of(Oc))
        d = Yc[:, None, None] - Ow
        W = 2 * torch.maximum(lv * d, (lv - 1) * d).mean(dim=2)
        C95 = ((Yc[:, None] >= Ow[:, :, IQ[0.025]]) & (Yc[:, None] <= Ow[:, :, IQ[0.975]])).float()
        return W, C95
    med_of = lambda Oc: Oc[:, IQ[0.5]][:, None, None]
    tg = time.time()
    W_fin, C_fin = grid_scores(O, Y)                                  # [NC, S]
    sync(); say(f"[{a.disease}] GPU: {len(S_GRID)} scaling factors x {NC:,} forecasts in {time.time() - tg:.2f} s")

    rdates = cells["reference_date"].values; tdates = cells["target_end_date"].values
    locs = cells["location"].values
    results = {}
    tf = time.time()
    for proto in ["final", "vintage"]:
        grow = (cells["g_final"] if proto == "final" else cells["g_vintage"]).values > GROW_THR
        s_used = np.ones(NC, "float32"); trained = np.zeros(NC, bool)
        for r in rounds:
            here = (rdates == r) & valid
            if not here.any():
                continue
            if proto == "final":
                Wt = W_fin
                ytr_ok = np.ones(NC, bool)
            else:
                v = asof_of[r]
                if v is None:
                    continue
                yv = vint[v].reindex(list(zip(locs, tdates))).values          # log1p of then-current values
                ytr_ok = ~np.isnan(yv)
            for g in (True, False):
                tgt = here & (grow == g)
                if not tgt.any():
                    continue
                trn = valid & (tdates < r) & (grow == g) & ytr_ok
                if trn.sum() < MIN_TRAIN:
                    continue
                ti = torch.tensor(np.where(trn)[0], device=dev)
                if proto == "final":
                    mw = W_fin[ti].mean(0)
                else:
                    Yv = torch.tensor(np.expm1(yv[trn]).astype("float32"), device=dev)
                    mw = grid_scores(O[ti], Yv)[0].mean(0)
                s_used[tgt] = float(S_GRID[int(torch.argmin(mw))]); trained[tgt] = True
        results[proto] = (s_used, trained, grow)
    sync(); say(f"[{a.disease}] real-time fitting (both protocols) in {time.time() - tf:.2f} s")

    # ---------------------------------------------------------------- evaluation + bootstrap
    one = int(np.searchsorted(S_GRID, 1.0)); ar = torch.arange(NC, device=dev)
    rows = []
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    for proto, (s_used, trained, grow) in results.items():
        si = torch.tensor(np.searchsorted(S_GRID, np.round(s_used, 2)), device=dev)
        ev = cells[["reference_date", "location", "horizon", "surge"]].copy()
        ev["growing"] = grow
        ev["wis_off"] = W_fin[:, one].cpu().numpy(); ev["wis_wid"] = W_fin[ar, si].cpu().numpy()
        ev["cov_off"] = C_fin[:, one].cpu().numpy(); ev["cov_wid"] = C_fin[ar, si].cpu().numpy()
        ev["s"] = s_used
        ev = ev[valid & trained].reset_index(drop=True)
        ev.to_parquet(T(f"widening_{proto}_by_cell.parquet"), index=False)
        if ev.empty:
            say(f"[{a.disease}] {proto}: no rounds with enough earlier data to learn the factor"); continue
        say(f"[{a.disease}] {proto}: {len(ev):,} cells evaluated; median factor growing = "
            f"{ev.loc[ev.growing, 's'].median():.2f}, not growing = {ev.loc[~ev.growing, 's'].median():.2f}")
        rid = pd.factorize(ev["reference_date"])[0]; R = rid.max() + 1
        Wi = torch.multinomial(torch.full((R,), 1.0 / R, device=dev), R * a.boot, replacement=True,
                               generator=gen).view(a.boot, R)
        Wc = torch.zeros(a.boot, R, device=dev).scatter_add_(1, Wi, torch.ones_like(Wi, dtype=torch.float32))
        mets = ["wis_off", "wis_wid", "cov_off", "cov_wid"]
        for gname, gm in {"all weeks": np.ones(len(ev), bool), "surge weeks": ev["surge"].values,
                          "non-surge weeks": ~ev["surge"].values, "growing cells": ev["growing"].values}.items():
            if gm.sum() < 20:
                continue
            Sg = np.zeros((R, 5), "float32")
            np.add.at(Sg[:, :4], rid[gm], ev.loc[gm, mets].values.astype("float32")); np.add.at(Sg[:, 4], rid[gm], 1)
            St = torch.tensor(Sg, device=dev); B = Wc @ St
            empty = B[:, 4] == 0                                  # resamples that drew no rounds of this group
            mb = B[:, :4] / B[:, 4:].clamp(min=1); mb[empty] = float("nan")
            pt = St[:, :4].sum(0) / St[:, 4].sum()
            q = lambda v: torch.nanquantile(v, torch.tensor([0.025, 0.975], device=dev)).cpu().numpy()
            out = {"wis_official": (pt[0], mb[:, 0]), "wis_widened": (pt[1], mb[:, 1]),
                   "cov95_official": (pt[2], mb[:, 2]), "cov95_widened": (pt[3], mb[:, 3]),
                   "wis_change_pct": (100 * (pt[1] / pt[0] - 1), 100 * (mb[:, 1] / mb[:, 0] - 1)),
                   "cov95_difference": (pt[3] - pt[2], mb[:, 3] - mb[:, 2])}
            for mname, (p_, v_) in out.items():
                lo, hi = q(v_)
                rows.append([a.disease, proto, gname, mname, float(p_), float(lo), float(hi), int(gm.sum()), R])
    tab = pd.DataFrame(rows, columns=["disease", "protocol", "group", "metric", "estimate", "lo", "hi", "n_cells", "n_rounds"])
    tab.to_csv(T("table12_realtime_widening.csv"), index=False)
    show = tab[tab.metric.isin(["wis_change_pct", "cov95_official", "cov95_widened", "cov95_difference"])].copy()
    show["value"] = show.apply(lambda r: f"{r.estimate:.3f} [{r.lo:.3f}, {r.hi:.3f}]", axis=1)
    say(f"[{a.disease}] table 12 (estimate [95% bootstrap interval]; WIS change in %, negative = better)\n"
        + show.pivot_table(index=["protocol", "group"], columns="metric", values="value", aggfunc="first").to_string())
    say(f"[{a.disease}] done; outputs in {a.out}")


if __name__ == "__main__":
    main()
