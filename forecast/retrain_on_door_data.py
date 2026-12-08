#!/usr/bin/env python3
"""Retrain the SARIMAX parameters on the door counter's own data.

Started by the dashboard's "Retrain model" button, which runs the GitHub Actions workflow
.github/workflows/retrain_model.yml. It can also be run by hand.

What it does:

1. reads the door's hourly entries and their weather from the Supabase view
   `hourly_entries_weather` (or a CSV export of it with --history-csv),
2. keeps the model's structure from models/model_config.json (order, seasonal order, log scale,
   exogenous columns) and re-estimates only the parameters, so forecast_next_hour.py needs no change,
3. holds out the last 7 days and scores three forecasters there, one hour ahead, opening hours only:
     * the new parameters (fitted on the days before the held-out week),
     * the parameters in use now (Melbourne at first),
     * "same hour last week" as a simple yardstick,
4. if the new parameters beat the ones in use (or --force), fits them again on all the data and
   overwrites models/sarimax_melbourne_params.json and models/model_config.json.
   The file name stays the same so the hourly job picks the new numbers up without changes;
   `sensor_id` and `timezone` in the config then name the door, and the forecasts' params_source follows.

Environment variables: SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, optional DEVICE_ID.

Usage:
  python forecast/retrain_on_door_data.py                 # retrain, keep the result only if it scores better
  python forecast/retrain_on_door_data.py --force         # keep the result even if it scores worse
  python forecast/retrain_on_door_data.py --dry-run       # score only, write nothing
  python forecast/retrain_on_door_data.py --history-csv hourly_entries_weather.csv --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forecast_next_hour import (CONFIG_PATH, PAGE_SIZE, PARAMS_PATH, SETTINGS_PATH,  # noqa: E402
                                exog_frame, supabase_headers)

warnings.filterwarnings("ignore")

TEST_HOURS = 168          # the held-out last week
WX = ["temperature_2m", "precipitation", "weather_code"]


# --------------------------------------------------------------------------- data
def fetch_view(url: str, key: str, device_id: str) -> pd.DataFrame:
    rows, offset = [], 0
    while True:
        r = requests.get(f"{url}/rest/v1/hourly_entries_weather", headers=supabase_headers(key), params={
            "select": "Sensor_Name,Sensing_Date,HourDay,Direction_1,Location," + ",".join(WX),
            "Sensor_Name": f"eq.{device_id}", "order": "Sensing_Date.asc,HourDay.asc",
            "limit": PAGE_SIZE, "offset": offset}, timeout=60)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows += batch
        offset += len(batch)
    return pd.DataFrame(rows)


def to_frame(view: pd.DataFrame) -> pd.DataFrame:
    """View rows -> hourly frame indexed by local hour: count + weather columns."""
    ts = pd.to_datetime(view["Sensing_Date"]) + pd.to_timedelta(view["HourDay"].astype(int), unit="h")
    d = pd.DataFrame({"count": pd.to_numeric(view["Direction_1"], errors="coerce").to_numpy(dtype=float),
                      **{c: pd.to_numeric(view[c], errors="coerce").to_numpy(dtype=float) if c in view
                         else np.nan for c in WX}}, index=pd.DatetimeIndex(ts))
    d = d[~d.index.duplicated(keep="last")].sort_index()
    d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="h"))
    d.index.name = "ts"
    return d


# --------------------------------------------------------------------------- model
def build_model(y: pd.Series, exog: pd.DataFrame | None, cfg: dict) -> SARIMAX:
    yy = np.log1p(y) if cfg["log_scale"] else y
    return SARIMAX(yy, exog=exog, order=tuple(cfg["order"]), seasonal_order=tuple(cfg["seasonal_order"]),
                   enforce_stationarity=False, enforce_invertibility=False)


def one_step(y: pd.Series, exog: pd.DataFrame | None, cfg: dict, params: dict, start) -> pd.Series:
    """One-hour-ahead predictions from `start` on, with fixed parameters."""
    m = build_model(y, exog, cfg)
    res = m.smooth([params[n] for n in m.param_names])
    p = res.get_prediction(start=start, dynamic=False).predicted_mean
    p = np.expm1(p) if cfg["log_scale"] else p
    return pd.Series(np.clip(np.asarray(p), 0, None), index=y.loc[start:].index)


def wape(actual: pd.Series, pred: pd.Series, mask: pd.Series) -> float:
    m = mask & actual.notna() & pred.notna()
    tot = actual[m].sum()
    return float((actual[m] - pred[m]).abs().sum() / tot) if tot > 0 else float("nan")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--force", action="store_true", help="keep the new parameters even if they score worse")
    ap.add_argument("--dry-run", action="store_true", help="score only; write no files and no Supabase row")
    ap.add_argument("--history-csv", help="CSV export of hourly_entries_weather instead of Supabase")
    args = ap.parse_args()

    cfg = json.loads(CONFIG_PATH.read_text())
    old_params = json.loads(PARAMS_PATH.read_text())
    settings = json.loads(SETTINGS_PATH.read_text())
    device_id = os.environ.get("DEVICE_ID") or settings["device_id"]
    open_hours = settings["open_hours"]
    url = os.environ.get("SUPABASE_URL", "").rstrip("/")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")

    if args.history_csv:
        view = pd.read_csv(args.history_csv)
        if "Sensor_Name" in view:
            view = view[view["Sensor_Name"] == device_id]
    else:
        if not url or not key:
            sys.exit("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set (or use --history-csv)")
        view = fetch_view(url, key, device_id)
    if view.empty:
        sys.exit(f"no hourly rows for {device_id}")
    d = to_frame(view)

    uses_weather = any(not c.startswith("dow_") for c in cfg["exog_cols"])
    if uses_weather:
        have = d["temperature_2m"].notna()
        if not have.any():
            sys.exit("the model uses weather but no weather is saved: run the hourly workflow once with "
                     "'backfill weather' ticked")
        d = d.loc[have.idxmax():]                                      # from the first hour with weather
        gaps = int(d["temperature_2m"].isna().sum())
        d[["temperature_2m", "precipitation"]] = d[["temperature_2m", "precipitation"]].interpolate(limit_direction="both")
        d["weather_code"] = d["weather_code"].ffill().bfill()
        if gaps:
            print(f"note: filled {gaps} hours of missing weather from the neighbouring hours")

    n_hours = int(d["count"].notna().sum())
    need = int(settings["min_history_hours"])
    if n_hours < need:
        sys.exit(f"only {n_hours} hours of door counts; retraining needs {need} (3 weeks)")

    y = d["count"]
    test_start = y.index[-TEST_HOURS]
    train = d.loc[: test_start - pd.Timedelta(hours=1)]
    open_mask = pd.Series(y.index.hour.isin(open_hours), index=y.index)

    # New config: same structure, door scaling, weather columns that never occur dropped.
    new_cfg = json.loads(json.dumps(cfg))
    if uses_weather:
        new_cfg["scaling"] = {
            "temperature_mean": float(train["temperature_2m"].mean()),
            "temperature_std": float(train["temperature_2m"].std() or 1.0),
            "precip_mean": float(train["precipitation"].mean()),
            "precip_std": float(train["precipitation"].std() or 1.0)}
    full_x = exog_frame(y.index, cfg["exog_cols"], new_cfg, d[WX]) if cfg["exog_cols"] else None
    if full_x is not None:
        keep = [c for c in full_x.columns
                if not (c.startswith("wx_") and full_x.loc[train.index, c].sum() == 0)]
        dropped = sorted(set(full_x.columns) - set(keep))
        if dropped:
            print(f"note: no training hours had {dropped}; those columns are dropped")
        new_cfg["exog_cols"] = keep
        full_x = full_x[keep] if keep else None

    # Fit on the training part.
    x_train = full_x.loc[train.index] if full_x is not None else None
    m = build_model(train["count"], x_train, new_cfg)
    start = [old_params.get(n, 0.0) for n in m.param_names]
    fit = m.fit(start_params=start, disp=False, maxiter=200)
    new_params_train = dict(zip(m.param_names, map(float, fit.params)))

    # Score on the held-out week: new vs current vs same-hour-last-week.
    test = y.loc[test_start:]
    tmask = open_mask.loc[test_start:]
    pred_new = one_step(y, full_x, new_cfg, new_params_train, test_start)
    old_x = exog_frame(y.index, cfg["exog_cols"], cfg, d[WX]) if cfg["exog_cols"] else None
    pred_old = one_step(y, old_x, cfg, old_params, test_start)
    naive = y.shift(168).loc[test_start:].fillna(y.shift(24).loc[test_start:])
    scores = {"wape_new": wape(test, pred_new, tmask), "wape_old": wape(test, pred_old, tmask),
              "wape_naive": wape(test, naive, tmask)}
    better = scores["wape_new"] <= scores["wape_old"] or np.isnan(scores["wape_old"])
    accepted = bool(better or args.force)

    print(f"door hours: {n_hours} ({y.index.min():%Y-%m-%d %H:%M} to {y.index.max():%Y-%m-%d %H:%M})")
    print(f"held-out week from {test_start:%Y-%m-%d %H:%M}, opening hours, one hour ahead:")
    print(f"  new parameters      WAPE {scores['wape_new']:.1%}")
    print(f"  parameters in use   WAPE {scores['wape_old']:.1%}")
    print(f"  same hour last week WAPE {scores['wape_naive']:.1%}")
    print("result:", "KEEP the new parameters" + (" (forced)" if args.force and not better else "")
          if accepted else "keep the CURRENT parameters (the new ones scored worse; use --force to override)")

    final_params = None
    if accepted:
        mf = build_model(y, full_x, new_cfg)
        fitf = mf.fit(start_params=[new_params_train[n] for n in mf.param_names], disp=False, maxiter=200)
        final_params = dict(zip(mf.param_names, map(float, fitf.params)))
        lat, lon = settings["default_location"]["lat"], settings["default_location"]["lon"]
        if "Location" in view and view["Location"].notna().any():
            try:
                lat, lon = (float(v) for v in str(view["Location"].dropna().iloc[-1]).split(","))
            except ValueError:
                pass
        new_cfg.update({
            "sensor_id": device_id, "timezone": settings["timezone"], "lat": lat, "lon": lon,
            "train": [f"{y.index.min():%Y-%m-%d}", f"{test_start - pd.Timedelta(hours=1):%Y-%m-%d}"],
            "val": [f"{test_start:%Y-%m-%d}", f"{y.index.max():%Y-%m-%d}"],
            "test": [f"{test_start:%Y-%m-%d}", f"{y.index.max():%Y-%m-%d}"],
            "open_hours": open_hours,
            "retrained": {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          "door_hours": n_hours,
                          "forced": bool(args.force and not better), **scores,
                          "note": "Final parameters are refitted on all door hours, including the held-out week."},
        })

    if args.dry_run:
        print("dry run: nothing written")
        return

    if accepted:
        PARAMS_PATH.write_text(json.dumps(final_params, indent=2) + "\n")
        CONFIG_PATH.write_text(json.dumps(new_cfg, indent=2) + "\n")
        print(f"wrote {PARAMS_PATH.relative_to(PARAMS_PATH.parents[1])} and {CONFIG_PATH.relative_to(CONFIG_PATH.parents[1])}")

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as fh:
            fh.write(f"## Retrain on {device_id}\n\n| | WAPE (held-out week, opening hours) |\n|---|---|\n"
                     f"| new parameters | {scores['wape_new']:.1%} |\n| parameters in use | {scores['wape_old']:.1%} |\n"
                     f"| same hour last week | {scores['wape_naive']:.1%} |\n\n"
                     f"**{'Kept the new parameters' if accepted else 'Kept the current parameters'}.** "
                     f"{n_hours} door hours used.\n")


if __name__ == "__main__":
    main()
