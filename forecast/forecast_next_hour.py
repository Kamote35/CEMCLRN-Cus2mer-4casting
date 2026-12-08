#!/usr/bin/env python3
"""Hourly "prepare this much" forecast for the CEMCLRN door counter.

Runs once an hour (see .github/workflows/hourly_forecast.yml). Each run:

1. reads the door's hourly counts from the Supabase `hourly_entries` view
   (Direction_1 = entries, Asia/Manila local time),
2. fetches the weather for the hours being forecast from the Open-Meteo forecast API,
3. applies the saved SARIMAX parameters (models/sarimax_melbourne_params.json and
   models/model_config.json) to the history, the same way `suggest_next_hour` in the
   training notebook does: no re-fitting, only the Kalman filter with fixed parameters,
4. upserts one row per forecast hour into the Supabase `forecasts` table,
5. saves the hourly weather (last 2 days and next 2 days) into `weather_hourly`, so the
   door counts have matching weather when the model is retrained on them.
   `--backfill-weather` fills it from the counter's first hour instead.

It forecasts the hour that is in progress (1 hour ahead of the last completed hour)
and the hour after it (2 hours ahead). The next run replaces the 2-hours-ahead row
with a fresher 1-hour-ahead one.

How much door history decides the method, and every row says which one it used:

* `sarimax`               at least `min_history_hours` (3 weeks) of door counts.
* `sarimax_short_history` at least `short_history_min_hours`; works, but the range is wide
                          and the daily pattern is still being learned. `low_confidence` is true.
* `demo_melbourne`        too little door data: replays the Melbourne sensor the model was
                          trained on (same weekday and hour) and scales it by `demo_capture_rate`.
                          `is_demo` is true, and the dashboard should label it as a demo.

Until the model is retrained on door data, the parameters come from Melbourne foot
traffic, so even `sarimax` rows carry `params_source` = the Melbourne training run.

Environment variables:
  SUPABASE_URL                e.g. https://xxxx.supabase.co
  SUPABASE_SERVICE_ROLE_KEY   service-role / secret key (writes to `forecasts`, reads the view)
  DEVICE_ID                   optional, overrides settings.json

Usage:
  python forecast/forecast_next_hour.py              # normal hourly run
  python forecast/forecast_next_hour.py --dry-run    # print the rows, write nothing
  python forecast/forecast_next_hour.py --backfill-weather   # also fill weather since the first door hour
  python forecast/forecast_next_hour.py --history-csv hourly.csv --dry-run
      # offline test: a CSV exported from hourly_entries instead of Supabase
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

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "models" / "model_config.json"
PARAMS_PATH = ROOT / "models" / "sarimax_melbourne_params.json"
SETTINGS_PATH = ROOT / "forecast" / "settings.json"
DEMO_SERIES_PATH = ROOT / "data" / "processed" / "melbourne_features.parquet"

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_PAST_DAYS = 2     # each run re-saves this many past days, so a missed run is filled in
MAX_PAST_DAYS = 92        # the forecast API's limit; older hours come from the archive API
PAGE_SIZE = 1000          # Supabase returns at most 1000 rows per request by default
ALPHA = 0.2               # 80% range, as in the notebook

# Same grouping and merge chain as the training notebook (sections 4 and 5).
MERGE_TO = {"thunderstorm": "heavy_rain", "heavy_rain": "light_rain",
            "light_rain": "overcast_fog", "overcast_fog": "clear", "other": "clear"}


def weather_group(code: int) -> str:
    if code <= 2:                                    return "clear"
    if code in (3, 45, 48):                          return "overcast_fog"
    if 51 <= code <= 57 or code in (61, 80):         return "light_rain"
    if code in (63, 65, 81, 82) or 66 <= code <= 67: return "heavy_rain"
    if code >= 95:                                   return "thunderstorm"
    return "other"


# --------------------------------------------------------------------------- Supabase
def supabase_headers(key: str) -> dict:
    h = {"apikey": key, "Content-Type": "application/json"}
    if key.startswith("eyJ"):          # legacy JWT keys also go in Authorization
        h["Authorization"] = f"Bearer {key}"
    return h


def fetch_hourly_entries(url: str, key: str, device_id: str) -> pd.DataFrame:
    """All rows of the hourly_entries view for one device, oldest first."""
    rows, offset = [], 0
    while True:
        r = requests.get(f"{url}/rest/v1/hourly_entries", headers=supabase_headers(key), params={
            "select": "Sensor_Name,Sensing_Date,HourDay,Direction_1,Location",
            "Sensor_Name": f"eq.{device_id}",
            "order": "Sensing_Date.asc,HourDay.asc",
            "limit": PAGE_SIZE, "offset": offset,
        }, timeout=60)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows += batch
        offset += len(batch)
    return pd.DataFrame(rows, columns=["Sensor_Name", "Sensing_Date", "HourDay", "Direction_1", "Location"])


def upsert_forecasts(url: str, key: str, rows: list[dict]) -> None:
    r = requests.post(f"{url}/rest/v1/forecasts", params={"on_conflict": "device_id,target_hour"},
                      headers={**supabase_headers(key), "Prefer": "resolution=merge-duplicates,return=minimal"},
                      data=json.dumps(rows), timeout=60)
    if r.status_code >= 300:
        raise RuntimeError(f"upsert into forecasts failed: HTTP {r.status_code} {r.text[:500]}")


def upsert_weather(url: str, key: str, device_id: str, weather: pd.DataFrame, now_local: pd.Timestamp,
                   lat: float, lon: float) -> int:
    """Save hourly weather rows into weather_hourly, 1000 rows per request."""
    rows = [{
        "device_id": device_id,
        "hour_local": t.isoformat(),
        "temperature_c": None if pd.isna(r["temperature_2m"]) else float(r["temperature_2m"]),
        "precipitation_mm": None if pd.isna(r["precipitation"]) else float(r["precipitation"]),
        "weather_code": None if pd.isna(r["weather_code"]) else int(r["weather_code"]),
        "is_forecast": bool(t > now_local),
        "source": r.get("source", "open-meteo forecast"),
        "lat": lat, "lon": lon,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    } for t, r in weather.iterrows()]
    for i in range(0, len(rows), PAGE_SIZE):
        r = requests.post(f"{url}/rest/v1/weather_hourly", params={"on_conflict": "device_id,hour_local"},
                          headers={**supabase_headers(key), "Prefer": "resolution=merge-duplicates,return=minimal"},
                          data=json.dumps(rows[i:i + PAGE_SIZE]), timeout=60)
        if r.status_code >= 300:
            raise RuntimeError(f"upsert into weather_hourly failed: HTTP {r.status_code} {r.text[:500]}")
    return len(rows)


def hourly_view_to_series(df: pd.DataFrame) -> pd.Series:
    """hourly_entries rows -> entries per local hour (naive Asia/Manila timestamps, hourly freq).

    Replaces the notebook's old door_events_to_hourly: the view already groups by hour
    in Manila time and fills hours with no crossings with 0.
    """
    if df.empty:
        return pd.Series(dtype=float, name="count")
    ts = pd.to_datetime(df["Sensing_Date"]) + pd.to_timedelta(df["HourDay"].astype(int), unit="h")
    s = pd.Series(pd.to_numeric(df["Direction_1"], errors="coerce").to_numpy(dtype=float),
                  index=pd.DatetimeIndex(ts), name="count")
    s = s.groupby(level=0).sum(min_count=1).sort_index()
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="h"))   # gaps stay NaN (= missing)
    s.index.name = "ts"
    return s


def location_from_view(df: pd.DataFrame, settings: dict) -> tuple[float, float]:
    loc = df["Location"].dropna() if "Location" in df else pd.Series(dtype=str)
    if len(loc):
        try:
            lat, lon = (float(x) for x in str(loc.iloc[-1]).split(","))
            return lat, lon
        except ValueError:
            pass
    return settings["default_location"]["lat"], settings["default_location"]["lon"]


# --------------------------------------------------------------------------- weather
def _open_meteo(endpoint: str, params: dict, source: str) -> pd.DataFrame:
    r = requests.get(endpoint, params={**params, "hourly": "temperature_2m,precipitation,weather_code"}, timeout=60)
    r.raise_for_status()
    w = pd.DataFrame(r.json()["hourly"])
    w["ts"] = pd.to_datetime(w.pop("time"))
    w["source"] = source
    return w.set_index("ts")


def fetch_weather(lat: float, lon: float, tz: str, past_days: int = 0) -> pd.DataFrame:
    """Open-Meteo forecast API: up to 92 past days plus the next 2 days, local time."""
    return _open_meteo(OPEN_METEO_URL, {"latitude": lat, "longitude": lon, "timezone": tz,
                                        "past_days": int(min(max(past_days, 0), MAX_PAST_DAYS)),
                                        "forecast_days": 2}, "open-meteo forecast")


def fetch_weather_since(lat: float, lon: float, tz: str, first_hour: pd.Timestamp, now_local: pd.Timestamp) -> pd.DataFrame:
    """Weather from first_hour up to tomorrow. Hours older than 92 days come from the archive API."""
    days = int((now_local.normalize() - first_hour.normalize()).days) + 1
    recent = fetch_weather(lat, lon, tz, max(days, WEATHER_PAST_DAYS))
    parts = [recent]
    if days > MAX_PAST_DAYS:
        end = (recent.index.min() - pd.Timedelta(days=1)).date()
        parts.insert(0, _open_meteo(OPEN_METEO_ARCHIVE_URL, {
            "latitude": lat, "longitude": lon, "timezone": tz,
            "start_date": str(first_hour.date()), "end_date": str(end)}, "open-meteo archive"))
    w = pd.concat(parts)
    w = w[~w.index.duplicated(keep="last")].sort_index()
    return w.loc[first_hour.normalize():]


def exog_frame(index: pd.DatetimeIndex, cols: list[str], cfg: dict, weather: pd.DataFrame | None) -> pd.DataFrame:
    """Build the model's exogenous columns, in the saved order, for the given local hours."""
    x = pd.DataFrame(index=index)
    for c in cols:
        if c.startswith("dow_"):
            x[c] = (index.dayofweek == int(c.split("_")[1])).astype(float)
    need_wx = [c for c in cols if not c.startswith("dow_")]
    if need_wx:
        if weather is None:
            raise RuntimeError("the model uses weather columns but no weather data is available")
        w = weather.reindex(index)
        if w[["temperature_2m", "precipitation", "weather_code"]].isna().any().any():
            raise RuntimeError("weather is missing for some of the hours the model needs")
        sc = cfg["scaling"]
        x["temp_z"] = (w["temperature_2m"] - sc["temperature_mean"]) / (sc["temperature_std"] or 1.0)
        x["precip_z"] = (w["precipitation"] - sc["precip_mean"]) / (sc["precip_std"] or 1.0)
        wx_cols = [c for c in cols if c.startswith("wx_")]
        cats = []
        for code in w["weather_code"].astype(int):
            cat = weather_group(code)
            while cat != "clear" and f"wx_{cat}" not in wx_cols:   # merged rare categories
                cat = MERGE_TO[cat]
            cats.append(cat)
        for c in wx_cols:
            x[c] = (np.array(cats) == c[3:]).astype(float)
    return x[cols].astype(float)


# --------------------------------------------------------------------------- model
def apply_saved_model(history: pd.Series, hist_exog: pd.DataFrame | None, fut_exog: pd.DataFrame | None,
                      cfg: dict, params: dict, steps: int) -> pd.DataFrame:
    """Same as the notebook's suggest_next_hour: fixed parameters, no re-fitting."""
    use_log = bool(cfg["log_scale"])
    y = np.log1p(history.astype(float)) if use_log else history.astype(float)
    m = SARIMAX(y, exog=hist_exog, order=tuple(cfg["order"]), seasonal_order=tuple(cfg["seasonal_order"]),
                enforce_stationarity=False, enforce_invertibility=False)
    missing = [n for n in m.param_names if n not in params]
    if missing:
        raise RuntimeError(f"saved parameters do not match model_config.json; missing: {missing}")
    res = m.smooth([params[n] for n in m.param_names])
    fc = res.get_forecast(steps=steps, exog=fut_exog)
    ci = fc.conf_int(alpha=ALPHA)
    back = (lambda v: np.expm1(v)) if use_log else (lambda v: v)
    return pd.DataFrame({
        "mean": np.clip(back(np.asarray(fc.predicted_mean)), 0, None),
        "lo80": np.clip(back(np.asarray(ci.iloc[:, 0])), 0, None),
        "hi80": np.clip(back(np.asarray(ci.iloc[:, 1])), 0, None),
    })


def demo_forecast(targets: pd.DatetimeIndex, cfg: dict, params: dict) -> pd.DataFrame:
    """Replay the Melbourne training sensor at the same weekday and hour as the first target."""
    d = pd.read_parquet(DEMO_SERIES_PATH)
    d = d.asfreq("h")
    cols = cfg["exog_cols"]
    steps = len(targets)
    first = targets[0]
    last_start = d.index[-steps]          # leave room for all steps inside the data
    cand = d.index[(d.index.dayofweek == first.dayofweek) & (d.index.hour == first.hour) & (d.index <= last_start)]
    start = cand[-1]
    hist = d.loc[: start - pd.Timedelta(hours=1)]
    fut = d.loc[start: start + pd.Timedelta(hours=steps - 1)]
    out = apply_saved_model(hist["count"], hist[cols] if cols else None, fut[cols] if cols else None,
                            cfg, params, steps)
    out["demo_source_hour"] = [f"{t:%Y-%m-%d %H:%M}" for t in fut.index]
    return out


# --------------------------------------------------------------------------- main
def run(args) -> list[dict]:
    cfg = json.loads(CONFIG_PATH.read_text())
    params = json.loads(PARAMS_PATH.read_text())
    settings = json.loads(SETTINGS_PATH.read_text())
    device_id = os.environ.get("DEVICE_ID") or settings["device_id"]
    tz = settings["timezone"]
    steps = int(settings["horizon_hours"])
    cols = list(cfg["exog_cols"])
    url = os.environ.get("SUPABASE_URL", "").rstrip("/")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")

    # 1. door history
    if args.history_csv:
        view = pd.read_csv(args.history_csv)
        view = view[view["Sensor_Name"] == device_id] if "Sensor_Name" in view else view
    else:
        if not url or not key:
            sys.exit("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set (or use --history-csv)")
        view = fetch_hourly_entries(url, key, device_id)
    history = hourly_view_to_series(view)

    now_local = pd.Timestamp(datetime.now(timezone.utc)).tz_convert(tz).tz_localize(None).floor("h")
    if args.now:
        now_local = pd.Timestamp(args.now).floor("h")
    history = history.loc[: now_local - pd.Timedelta(hours=1)]            # completed hours only
    last_obs = history.index.max() if len(history) else now_local - pd.Timedelta(hours=1)
    targets = pd.date_range(last_obs + pd.Timedelta(hours=1), periods=steps, freq="h")
    n_hours = int(history.notna().sum())

    if n_hours >= settings["min_history_hours"]:
        method = "sarimax"
    elif n_hours >= settings["short_history_min_hours"]:
        method = "sarimax_short_history"
    else:
        method = "demo_melbourne"

    # 2. weather (for the model if it uses weather, and always for the dashboard)
    lat, lon = location_from_view(view, settings)
    weather, weather_error = None, None
    uses_weather = any(not c.startswith("dow_") for c in cols)
    try:
        if args.backfill_weather and len(history):
            weather = fetch_weather_since(lat, lon, tz, history.index.min(), now_local)
        else:
            past_days = (int(np.ceil(len(history) / 24)) + 1) if (uses_weather and method != "demo_melbourne") else 0
            weather = fetch_weather(lat, lon, tz, max(past_days, WEATHER_PAST_DAYS))
    except Exception as e:                       # weather is optional unless the model needs it
        weather_error = f"{type(e).__name__}: {e}"
        print(f"warning: weather fetch failed ({weather_error})", file=sys.stderr)

    if weather_error and uses_weather and method != "demo_melbourne":
        raise RuntimeError(f"model needs weather but the fetch failed: {weather_error}")

    # 3. forecast
    note = []
    if method == "demo_melbourne":
        out = demo_forecast(targets, cfg, params)
        scale = float(settings["demo_capture_rate"])
        note.append(f"DEMO: only {n_hours} h of door data (need {settings['short_history_min_hours']}+). "
                    f"Melbourne sensor {cfg['sensor_id']} pedestrians x {scale} capture rate, same weekday and hour.")
    else:
        hist = history.asfreq("h")
        if uses_weather:
            covered = hist.index.intersection(weather.index) if weather is not None else hist.index[:0]
            hist = hist.loc[covered.min():] if len(covered) else hist
        hist_exog = exog_frame(hist.index, cols, cfg, weather) if cols else None
        fut_exog = exog_frame(targets, cols, cfg, weather) if cols else None
        out = apply_saved_model(hist, hist_exog, fut_exog, cfg, params, steps)
        scale = float(settings["door_capture_rate"])
        if method == "sarimax_short_history":
            note.append(f"Short history: {n_hours} h of door data; full confidence after "
                        f"{settings['min_history_hours']} h.")
    note.append(f"Parameters trained on {cfg['timezone']} sensor {cfg['sensor_id']} "
                f"({cfg['train'][0]} to {cfg['val'][1]}); retrain on door data when ready.")

    ing = settings["ingredient"]
    issued = datetime.now(timezone.utc).isoformat(timespec="seconds")
    model_version = (f"sarimax{tuple(cfg['order'])}x{tuple(cfg['seasonal_order'])}"
                     f"|{cfg['timezone']}#{cfg['sensor_id']}|{cfg['train'][0]}..{cfg['val'][1]}")
    rows = []
    for i, t in enumerate(targets):
        mean, lo, hi = (float(out.iloc[i][k]) * scale for k in ("mean", "lo80", "hi80"))
        w = weather.loc[t] if weather is not None and t in weather.index else None
        rows.append({
            "device_id": device_id,
            "target_hour": t.tz_localize(tz).isoformat(),
            "target_hour_local": t.isoformat(),
            "horizon_hours": i + 1,
            "issued_at": issued,
            "method": method,
            "is_demo": method == "demo_melbourne",
            "low_confidence": method != "sarimax",
            "history_hours": n_hours,
            "last_observed_hour_local": last_obs.isoformat() if n_hours else None,
            "is_open_hour": int(t.hour) in settings["open_hours"],
            "forecast_count": round(mean, 2),
            "lo80": round(lo, 2),
            "hi80": round(hi, 2),
            "ingredient": ing["name"],
            "ingredient_unit": ing["unit"],
            "prepare_amount": round(hi * float(ing["order_share"]) * float(ing["amount_per_dish"]), 1),
            "ingredient_placeholder": bool(ing.get("placeholder", False)),
            "temperature_c": None if w is None else float(w["temperature_2m"]),
            "precipitation_mm": None if w is None else float(w["precipitation"]),
            "weather_code": None if w is None or pd.isna(w["weather_code"]) else int(w["weather_code"]),
            "params_source": f"{cfg['timezone']} sensor {cfg['sensor_id']}",
            "model_version": model_version,
            "note": " ".join(note),
        })

    if args.dry_run:
        print(json.dumps(rows, indent=2))
        if weather is not None:
            print(f"weather: {len(weather)} hours from {weather.index.min()} to {weather.index.max()} (not saved: dry run)")
    else:
        upsert_forecasts(url, key, rows)
        if weather is not None and not args.history_csv:
            n = upsert_weather(url, key, device_id, weather, now_local, lat, lon)
            print(f"saved {n} weather hours ({weather.index.min():%Y-%m-%d %H:%M} to {weather.index.max():%Y-%m-%d %H:%M})")
        for r in rows:
            print(f"{r['target_hour_local']}  {r['method']:<22} count={r['forecast_count']:.1f} "
                  f"(80%: {r['lo80']:.1f}-{r['hi80']:.1f})  prepare={r['prepare_amount']:.0f}{r['ingredient_unit']}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dry-run", action="store_true", help="print the rows instead of writing them")
    p.add_argument("--history-csv", help="CSV export of hourly_entries to use instead of Supabase")
    p.add_argument("--backfill-weather", action="store_true",
                   help="save weather for every hour since the counter's first event, not only the last 2 days")
    p.add_argument("--now", help="pretend the local time is this (e.g. '2026-12-08 11:05'), for testing")
    run(p.parse_args())


if __name__ == "__main__":
    main()
