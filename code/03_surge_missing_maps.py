#!/usr/bin/env python3
"""
FluSight step 3 (GPU + parallel): (1) who goes missing, (2) a real-time surge fix, (3) state maps.
Selorm Buaka

Part 1  Informative missingness, sharper test
        - each designated team model's CAUTION (log width of its 95% interval relative to the
          median ensemble in the same cell) and SKILL (log WIS relative to the ensemble)
        - do cautious (or less skilful) models skip surge rounds more often?  Logistic regression
          inside models' active periods, model fixed effects, SEs clustered by model
        - in each round: caution of the models that submitted vs the active models that did not
        - by state: share of active models that left the state out (did not submit, or skipped it)
Part 2  Real-time interval widening during growth
        - quantiles are widened around the median: q' = median + s (q - median)
        - s is chosen separately for "growing" and "not growing" cells (each state's own observed
          2-week growth before the forecast date), using ONLY cells whose outcome was already
          observed before the round (no look-ahead); grid search on the GPU
        - applied to the official CDC ensemble; WIS and coverage before/after, block bootstrap
Part 3  State results for QGIS: one GeoJSON (all states, DC, PR) + PNG choropleths

Usage
  python 03_surge_missing_maps.py --hub HUB --out OUT --cache CACHE.parquet --states us-states.json
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
from flu_common import LEVELS, NQ, IQ, say, season_of, load_forecasts, load_truth, designated, wide

GROW_THR = 0.10            # 2-week log growth above this = "growing"
S_GRID = np.round(np.arange(0.40, 3.001, 0.05), 2)
MIN_TRAIN = 200            # cells needed before a round's widening factor is learned (else s = 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--cache", required=True); ap.add_argument("--states", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    ap.add_argument("--boot", type=int, default=10000); ap.add_argument("--seed", type=int, default=100)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); T = lambda n: os.path.join(a.out, n)

    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    say("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "(no GPU -- CPU)")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    lv = torch.tensor(LEVELS, dtype=torch.float32, device=dev)
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)

    # ------------------------------------------------------------ data
    fc = load_forecasts(a.hub, a.cache, a.workers)
    idx, vals = wide(fc); del fc
    truth = load_truth(a.hub)
    tv = truth.set_index(["location", "date"])["value"]
    y_all = tv.reindex(list(zip(idx["location"], idx["target_end_date"]))).values.astype("float32")
    ok = ~np.isnan(y_all)
    idx, vals, y_all = idx[ok].reset_index(drop=True), vals[ok], y_all[ok]
    des = designated(a.hub)
    team = sorted(m for m in idx["model"].unique() if des.get(m, False) and not m.startswith("FluSight-"))
    slot = {m: k for k, m in enumerate(team)}
    idx["cell"] = idx.groupby(["reference_date", "horizon", "location"]).ngroup()
    cells = (idx[["cell", "reference_date", "horizon", "location", "target_end_date"]]
             .drop_duplicates("cell").sort_values("cell").reset_index(drop=True))
    NC, M = len(cells), len(team)
    say(f"{len(idx):,} scored forecasts; {NC:,} cells; {M} designated team models")

    # US national surge flag per round (same definition as steps 1-2)
    us = truth[truth.location == "US"].copy(); us["date"] = pd.to_datetime(us["date"]); us = us.sort_values("date")
    us["season"] = us["date"].map(season_of)
    us["g2"] = np.log1p(us["value"]) - np.log1p(us["value"]).shift(2)
    us["surge"] = us["g2"] >= us.groupby("season")["g2"].transform(lambda g: g.quantile(0.85))
    surge_r = dict(zip(us["date"].dt.strftime("%Y-%m-%d"), us["surge"]))
    cells["surge"] = cells["reference_date"].map(surge_r).fillna(False).astype(bool)

    # each state's own observed 2-week growth before the forecast date (known in real time)
    tr = truth.copy(); tr["date"] = pd.to_datetime(tr["date"])
    lg = tr.set_index(["location", "date"])["value"].pipe(np.log1p)
    rd = pd.to_datetime(cells["reference_date"])
    l1 = lg.reindex(list(zip(cells["location"], rd - pd.Timedelta(days=7)))).values
    l3 = lg.reindex(list(zip(cells["location"], rd - pd.Timedelta(days=21)))).values
    cells["growth2"] = l1 - l3
    cells["growing"] = cells["growth2"] > GROW_THR

    # ------------------------------------------------------------ GPU: per-forecast scores
    tg = time.time()
    Q = torch.tensor(vals, device=dev); Y = torch.tensor(y_all, device=dev)
    def wis_of(Qx, Yx):
        d = Yx[:, None] - Qx
        return 2 * torch.maximum(lv * d, (lv - 1) * d).mean(dim=1)
    wis_f = wis_of(Q, Y)
    width_f = Q[:, IQ[0.975]] - Q[:, IQ[0.025]]
    # median ensemble of available designated models per cell
    X = torch.full((NC, M, NQ), float("nan"), device=dev)
    sel = idx["model"].isin(team).values
    X[torch.tensor(idx.loc[sel, "cell"].values, device=dev),
      torch.tensor(idx.loc[sel, "model"].map(slot).values, device=dev)] = Q[torch.tensor(np.where(sel)[0], device=dev)]
    ens = torch.sort(torch.nanmedian(X, dim=1).values, dim=1).values
    yc = torch.tensor(tv.reindex(list(zip(cells["location"], cells["target_end_date"]))).values.astype("float32"),
                      device=dev)
    wis_ens = wis_of(ens, yc); width_ens = ens[:, IQ[0.975]] - ens[:, IQ[0.025]]
    sync(); say(f"GPU: scored {len(idx):,} forecasts and {NC:,} ensembles in {time.time() - tg:.2f} s")

    idx["wis"] = wis_f.cpu().numpy(); idx["width"] = width_f.cpu().numpy()
    ce = pd.DataFrame({"cell": cells["cell"], "wis_ens": wis_ens.cpu().numpy(), "width_ens": width_ens.cpu().numpy()})
    tm = idx[sel].merge(ce, on="cell")
    tm["log_width_ratio"] = np.log((tm["width"] + 1) / (tm["width_ens"] + 1))
    tm["log_wis_ratio"] = np.log((tm["wis"] + 1) / (tm["wis_ens"] + 1))
    prof = tm.groupby("model").agg(n_forecasts=("cell", "size"), caution=("log_width_ratio", "median"),
                                   rel_skill=("log_wis_ratio", "median")).reset_index()
    prof = prof[prof.n_forecasts >= 50]
    prof["caution_z"] = (prof["caution"] - prof["caution"].mean()) / prof["caution"].std()
    prof["skill_z"] = (prof["rel_skill"] - prof["rel_skill"].mean()) / prof["rel_skill"].std()
    prof.to_csv(T("table7_model_caution_skill.csv"), index=False)
    say(f"model profiles: {len(prof)} models (caution = log 95% width vs ensemble; rel_skill = log WIS vs ensemble, higher = worse)")

    # ------------------------------------------------------------ Part 1: submission behaviour
    sub = idx[sel][["model", "reference_date"]].drop_duplicates()
    sub["season"] = pd.to_datetime(sub["reference_date"]).map(season_of)
    span = sub.groupby(["model", "season"])["reference_date"].agg(["min", "max"]).reset_index()
    rounds = pd.DataFrame({"reference_date": sorted(cells["reference_date"].unique())})
    rounds["season"] = pd.to_datetime(rounds["reference_date"]).map(season_of)
    act = rounds.merge(span, on="season")
    act = act[(act.reference_date >= act["min"]) & (act.reference_date <= act["max"])][["model", "reference_date", "season"]]
    act = act.merge(sub.assign(submitted=1)[["model", "reference_date", "submitted"]], how="left").fillna({"submitted": 0})
    act["surge"] = act["reference_date"].map(surge_r).fillna(False).astype(int)
    act = act.merge(prof[["model", "caution_z", "skill_z"]], on="model", how="inner")

    t8 = act.groupby(["surge", "submitted"])[["caution_z", "skill_z"]].mean().reset_index()
    t8["models_x_rounds"] = act.groupby(["surge", "submitted"]).size().values
    t8.to_csv(T("table8_caution_of_submitters_vs_missing.csv"), index=False)
    say("table 8: mean caution / skill (z) of submitting vs missing active models\n" + t8.round(3).to_string(index=False))

    try:
        import statsmodels.formula.api as smf
        dd = act.copy()
        dd = dd[dd.groupby("model")["submitted"].transform(lambda s: 0 < s.mean() < 1)]
        fit = smf.logit("submitted ~ surge + surge:caution_z + surge:skill_z + C(season) + C(model)", data=dd).fit(
            disp=0, maxiter=300, cov_type="cluster", cov_kwds={"groups": pd.factorize(dd["model"])[0]})
        co = pd.DataFrame({"coef": fit.params, "se": fit.bse, "p": fit.pvalues})
        co = co[~co.index.str.startswith("C(")]
        co["odds_ratio"] = np.exp(co.coef); co["or_lo"] = np.exp(co.coef - 1.96 * co.se); co["or_hi"] = np.exp(co.coef + 1.96 * co.se)
        co.to_csv(T("table9_logit_who_skips_surges.csv"))
        say(f"table 9: who skips surge rounds ({len(dd)} model-rounds, {dd.model.nunique()} models; OR per 1 SD)\n"
            + co[["odds_ratio", "or_lo", "or_hi", "p"]].round(3).to_string())
    except Exception as e:
        say("table 9 skipped:", e)
    try:   # robustness: linear probability model, same fixed effects (no separation / convergence issues)
        lpm = smf.ols("submitted ~ surge + surge:caution_z + surge:skill_z + C(season) + C(model)", data=dd).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(dd["model"])[0]})
        cl = pd.DataFrame({"coef": lpm.params, "se": lpm.bse, "p": lpm.pvalues})
        cl = cl[cl.index.isin(["surge", "surge:caution_z", "surge:skill_z"])]
        cl.to_csv(T("table9b_lpm_who_skips_surges.csv"))
        say("table 9b: linear probability model (change in P(submit), per 1 SD)\n" + cl.round(3).to_string())
    except Exception as e:
        say("table 9b skipped:", e)

    # by state: share of active models that did not forecast the state in that round
    covered = idx[sel][["model", "reference_date", "location"]].drop_duplicates().assign(has=1)
    locs = sorted(cells["location"].unique())
    st = act[["model", "reference_date", "surge"]].merge(pd.DataFrame({"location": locs}), how="cross")
    st = st.merge(covered, how="left", on=["model", "reference_date", "location"]).fillna({"has": 0})
    loc_miss = st.groupby("location").agg(missing_share=("has", lambda h: 1 - h.mean())).reset_index()
    loc_miss_s = st[st.surge == 1].groupby("location").agg(missing_share_surge=("has", lambda h: 1 - h.mean())).reset_index()

    # ------------------------------------------------------------ Part 2: real-time widening (official ensemble)
    off = idx[idx.model == "FluSight-ensemble"]
    O = torch.full((NC, NQ), float("nan"), device=dev)
    O[torch.tensor(off["cell"].values, device=dev)] = Q[torch.tensor(off.index.values, device=dev)]
    has_o = ~torch.isnan(O[:, 0])
    tw = time.time()
    S = torch.tensor(S_GRID, dtype=torch.float32, device=dev)
    med = O[:, IQ[0.5]][:, None, None]
    Ow = med + S[None, :, None] * (O[:, None, :] - med)               # [C, S, 23]
    d = yc[:, None, None] - Ow
    W = 2 * torch.maximum(lv * d, (lv - 1) * d).mean(dim=2)            # [C, S] WIS for every factor
    cov95_s = ((yc[:, None] >= Ow[:, :, IQ[0.025]]) & (yc[:, None] <= Ow[:, :, IQ[0.975]])).float()
    W = torch.where(has_o[:, None], W, torch.full_like(W, float("nan")))
    rdates = cells["reference_date"].values; tdates = cells["target_end_date"].values
    grow = cells["growing"].values; valid = has_o.cpu().numpy() & ~np.isnan(cells["growth2"].values)
    s_used = np.ones(NC, dtype="float32"); trained = np.zeros(NC, bool)
    for r in sorted(set(rdates)):
        here = (rdates == r) & valid
        for g in (True, False):
            tgt = here & (grow == g)
            if not tgt.any():
                continue
            trn = valid & (tdates < r) & (grow == g)              # outcome already observed before round r
            if trn.sum() < MIN_TRAIN:
                continue
            mw = torch.nanmean(W[torch.tensor(trn, device=dev)], dim=0)
            s_used[tgt] = float(S_GRID[int(torch.argmin(mw))]); trained[tgt] = True
    sidx = torch.tensor(np.searchsorted(S_GRID, np.round(s_used, 2)), device=dev)
    ar = torch.arange(NC, device=dev)
    wis_w = W[ar, sidx]; cov_w = cov95_s[ar, sidx]
    one = int(np.searchsorted(S_GRID, 1.0))
    wis_o = W[:, one]; cov_o = cov95_s[:, one]
    sync(); say(f"GPU: widening grid ({len(S_GRID)} factors x {NC:,} cells) and real-time fitting in {time.time() - tw:.2f} s")

    ev = cells.copy()
    ev["wis_official"] = wis_o.cpu().numpy(); ev["wis_widened"] = wis_w.cpu().numpy()
    ev["cov95_official"] = cov_o.cpu().numpy(); ev["cov95_widened"] = cov_w.cpu().numpy()
    ev["s"] = s_used; ev["trained"] = trained
    ev = ev[valid & trained].reset_index(drop=True)
    ev.to_parquet(T("scores_widening_by_cell.parquet"), index=False)
    say(f"evaluated {len(ev):,} cells with a factor learned from earlier rounds; "
        f"median factor growing = {ev.loc[ev.growing, 's'].median():.2f}, not growing = {ev.loc[~ev.growing, 's'].median():.2f}")

    # block bootstrap over rounds on the GPU
    tb = time.time()
    rid = pd.factorize(ev["reference_date"])[0]; R = rid.max() + 1
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    Wi = torch.multinomial(torch.full((R,), 1.0 / R, device=dev), R * a.boot, replacement=True, generator=gen).view(a.boot, R)
    Wc = torch.zeros(a.boot, R, device=dev).scatter_add_(1, Wi, torch.ones_like(Wi, dtype=torch.float32))
    mets = ["wis_official", "wis_widened", "cov95_official", "cov95_widened"]
    rows = []
    for gname, gm in {"all weeks": np.ones(len(ev), bool), "surge weeks": ev["surge"].values,
                      "non-surge weeks": ~ev["surge"].values, "growing cells": ev["growing"].values}.items():
        Sg = np.zeros((R, len(mets) + 1), "float32")
        np.add.at(Sg[:, :-1], rid[gm], ev.loc[gm, mets].values.astype("float32")); np.add.at(Sg[:, -1], rid[gm], 1)
        St = torch.tensor(Sg, device=dev); B = Wc @ St
        mean_b = B[:, :-1] / B[:, -1:].clamp(min=1); pt = St[:, :-1].sum(0) / St[:, -1].sum()
        q = lambda v: torch.quantile(v, torch.tensor([0.025, 0.975], device=dev)).cpu().numpy()
        for j, mname in enumerate(mets):
            lo, hi = q(mean_b[:, j]); rows.append([gname, mname, float(pt[j]), lo, hi, int(gm.sum())])
        rel = 100 * (mean_b[:, 1] / mean_b[:, 0] - 1); lo, hi = q(rel)
        rows.append([gname, "wis_change_pct", float(100 * (pt[1] / pt[0] - 1)), lo, hi, int(gm.sum())])
    t10 = pd.DataFrame(rows, columns=["group", "metric", "estimate", "lo", "hi", "n_cells"])
    t10.to_csv(T("table10_realtime_widening.csv"), index=False)
    sync(); say(f"GPU bootstrap {a.boot:,} resamples in {time.time() - tb:.2f} s")
    say("table 10: official ensemble vs real-time widened (WIS lower = better; 95% coverage target 0.95)\n"
        + t10.pivot_table(index="group", columns="metric", values="estimate").round(3).to_string())

    # ------------------------------------------------------------ Part 3: state table, GeoJSON, PNG maps
    ce2 = ev.groupby("location").agg(cov95_official=("cov95_official", "mean"), cov95_widened=("cov95_widened", "mean"),
                                     wis_official=("wis_official", "mean"), wis_widened=("wis_widened", "mean")).reset_index()
    cs = ev[ev.surge].groupby("location").agg(cov95_official_surge=("cov95_official", "mean"),
                                              cov95_widened_surge=("cov95_widened", "mean"),
                                              wis_official_surge=("wis_official", "mean"),
                                              wis_widened_surge=("wis_widened", "mean")).reset_index()
    stt = ce2.merge(cs, on="location", how="left").merge(loc_miss, on="location", how="left").merge(loc_miss_s, on="location", how="left")
    stt["wis_change_pct_surge"] = 100 * (stt["wis_widened_surge"] / stt["wis_official_surge"] - 1)
    names = truth.drop_duplicates("location").set_index("location")["location_name"]
    stt["location_name"] = stt["location"].map(names)
    stt.to_csv(T("table11_state_results.csv"), index=False)
    s_only = stt[stt.location != "US"]
    try:
        from scipy.stats import spearmanr
        rho, p = spearmanr(s_only["missing_share_surge"], s_only["cov95_official_surge"], nan_policy="omit")
        say(f"across states: missing share in surge rounds vs official 95% coverage in surge rounds: Spearman rho = {rho:.2f} (p = {p:.3f})")
    except Exception as e:
        say("correlation skipped:", e)

    gj = json.load(open(a.states))
    props = stt.set_index("location").to_dict("index")
    feats = []
    for f in gj["features"]:
        p = props.get(f["id"])
        if p is None:
            continue
        p = {k: (None if (isinstance(v, float) and np.isnan(v)) else (round(v, 4) if isinstance(v, float) else v))
             for k, v in p.items()}
        p["fips"] = f["id"]
        feats.append({"type": "Feature", "id": f["id"], "properties": p, "geometry": f["geometry"]})
    with open(T("flusight_state_results.geojson"), "w") as fh:
        json.dump({"type": "FeatureCollection", "features": feats}, fh)
    say(f"GeoJSON written with {len(feats)} states/territories")

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon
        from matplotlib.collections import PatchCollection
        def rings(geom):
            if geom["type"] == "Polygon":
                return [geom["coordinates"][0]]
            return [poly[0] for poly in geom["coordinates"]]
        def choropleth(col, title, fname, cmap):
            fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
            patches, values = [], []
            for f in feats:
                if f["id"] in ("02", "15", "72"):          # lower 48 + DC on the PNG; all in the GeoJSON
                    continue
                v = f["properties"].get(col)
                for r in rings(f["geometry"]):
                    patches.append(Polygon(np.array(r), closed=True)); values.append(np.nan if v is None else v)
            pc = PatchCollection(patches, cmap=cmap, edgecolor="white", linewidth=0.5)
            pc.set_array(np.ma.masked_invalid(values)); ax.add_collection(pc)
            ax.set_xlim(-125, -66.5); ax.set_ylim(24, 50); ax.set_aspect(1.25); ax.axis("off")
            fig.colorbar(pc, ax=ax, shrink=0.6); ax.set_title(title, loc="left")
            fig.savefig(T(fname), dpi=200); plt.close(fig)
        choropleth("missing_share_surge", "Share of active models that left the state out (surge rounds)",
                   "map1_missing_share_surge.png", "Oranges")
        choropleth("cov95_official_surge", "CDC ensemble 95% interval coverage in surge rounds (target 0.95)",
                   "map2_coverage_surge.png", "Blues")
        choropleth("wis_change_pct_surge", "Change in WIS from real-time widening, surge rounds (%; negative = better)",
                   "map3_widening_gain_surge.png", "Greens_r")
        say("PNG maps written")
    except Exception as e:
        say("maps skipped:", e)
    say("done; outputs in", a.out)


if __name__ == "__main__":
    main()
