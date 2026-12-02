"""
Shared helpers for the FluSight project (Selorm Buaka).
Reading the hub, the one-file parquet cache, truth data, designated models, season labels.
"""
import glob, os, re, time
import numpy as np
import pandas as pd

TARGET = "wk inc flu hosp"
LEVELS = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                   0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99])
NQ = len(LEVELS)
IQ = {round(float(v), 3): k for k, v in enumerate(LEVELS)}      # quantile level -> column


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def season_of(d):
    y = d.year if d.month >= 8 else d.year - 1
    return f"{y}-{str(y + 1)[2:]}"


def _fix_loc(s):
    s = s.astype(str).str.zfill(2)
    return s.where(s != "0U", "US")


def read_one(f, target=TARGET):
    """One model-output file -> long table of quantile forecasts for one target (default: flu hospitalisations)."""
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
    d = d[(d["target"] == target) & (d["output_type"] == "quantile")]
    if d.empty:
        return None
    d = d.assign(q=pd.to_numeric(d["output_type_id"], errors="coerce").round(3),
                 value=pd.to_numeric(d["value"], errors="coerce"))
    d = d[d["horizon"].between(0, 3) & d["q"].isin(np.round(LEVELS, 3)) & d["value"].notna()]
    if d.empty:
        return None
    out = pd.DataFrame({"model": model, "reference_date": m.group(1),
                        "horizon": d["horizon"].astype("int8").values,
                        "location": _fix_loc(d["location"]).values,
                        "target_end_date": d["target_end_date"].astype(str).str[:10].values,
                        "q": d["q"].astype("float32").values, "value": d["value"].astype("float32").values})
    return out


def load_forecasts(hub, cache, workers=1, target=TARGET):
    """All quantile forecasts as one table. The first call reads the ~4,600 hub files in parallel and
    saves one parquet file (`cache`); later calls just load that file (seconds instead of minutes)."""
    if cache and os.path.exists(cache):
        t0 = time.time(); fc = pd.read_parquet(cache)
        say(f"loaded cache {cache}: {len(fc):,} rows in {time.time() - t0:.1f} s")
        return fc
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    reader = partial(read_one, target=target)
    files = sorted(f for f in glob.glob(os.path.join(hub, "model-output", "*", "*"))
                   if f.endswith((".csv", ".parquet")))
    say(f"reading {len(files)} hub files with {workers} worker process(es) ...")
    t0 = time.time()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = [p for p in ex.map(reader, files, chunksize=16) if p is not None]
    else:
        parts = [p for p in map(reader, files) if p is not None]
    fc = pd.concat(parts, ignore_index=True)
    say(f"read {len(fc):,} quantile rows in {time.time() - t0:.1f} s")
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        fc.to_parquet(cache, index=False)
        say(f"saved cache {cache}")
    return fc


def load_truth(hub):
    t = pd.read_csv(os.path.join(hub, "target-data", "target-hospital-admissions.csv"), dtype={"location": str})
    t["location"] = _fix_loc(t["location"])
    return t[["date", "location", "location_name", "value"]]


def designated(hub):
    out = {}
    for f in glob.glob(os.path.join(hub, "model-metadata", "*.y*ml")):
        txt = open(f, encoding="utf-8", errors="ignore").read()
        m = re.search(r"^designated_model:\s*(\S+)", txt, re.M | re.I)
        out[os.path.splitext(os.path.basename(f))[0]] = bool(m and m.group(1).strip().lower() == "true")
    return out


def wide(fc):
    """One row per forecast (model, round, horizon, location) with all 23 quantiles, sorted."""
    w = fc.pivot_table(index=["model", "reference_date", "horizon", "location", "target_end_date"],
                       columns="q", values="value", aggfunc="first", observed=True)
    w = w.reindex(columns=np.round(LEVELS, 3).astype("float32")).dropna()
    return w.index.to_frame(index=False), np.sort(w.values.astype("float32"), axis=1)
