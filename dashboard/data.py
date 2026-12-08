"""Data access for the CEMCLRN dashboard.

Two sources with the same methods:

* SupabaseSource reads the tables and views made by sensor_and_db/supabase_setup.sql
  through Supabase's REST API, with the service-role key kept in Streamlit secrets
  (server side only; it never reaches the browser).
* SampleSource makes up a month of cafe-like data, so the dashboard can be previewed
  before the counter has collected anything. The page says "SAMPLE DATA" when it is used.

All times returned here are naive Asia/Manila local times.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

PAGE_SIZE = 1000          # Supabase returns at most 1000 rows per request by default
TZ = ZoneInfo("Asia/Manila")


def now_local() -> pd.Timestamp:
    """Current Manila time. CEMCLRN_NOW (e.g. '2026-12-08 12:20') overrides it, for testing only."""
    import os
    if os.environ.get("CEMCLRN_NOW"):
        return pd.Timestamp(os.environ["CEMCLRN_NOW"])
    return pd.Timestamp(datetime.now(timezone.utc)).tz_convert(TZ).tz_localize(None)


# --------------------------------------------------------------------------- Supabase
class SupabaseSource:
    is_sample = False

    def __init__(self, url: str, key: str, device_id: str):
        self.url = url.rstrip("/")
        self.key = key
        self.device_id = device_id
        self.headers = {"apikey": key}
        if key.startswith("eyJ"):            # legacy JWT keys also go in Authorization
            self.headers["Authorization"] = f"Bearer {key}"

    def _get(self, table: str, params: list[tuple[str, str]], limit: int | None = None) -> list[dict]:
        rows, offset = [], 0
        while True:
            page = PAGE_SIZE if limit is None else min(PAGE_SIZE, limit - len(rows))
            r = requests.get(f"{self.url}/rest/v1/{table}", headers=self.headers,
                             params=params + [("limit", str(page)), ("offset", str(offset))], timeout=30)
            if r.status_code >= 300:
                raise RuntimeError(f"Supabase {table}: HTTP {r.status_code} {r.text[:300]}")
            batch = r.json()
            rows += batch
            offset += len(batch)
            if len(batch) < page or (limit is not None and len(rows) >= limit):
                return rows

    def hourly(self, start: date, end: date) -> pd.DataFrame:
        """Completed hours from the hourly_entries view: ts, entries, exits."""
        rows = self._get("hourly_entries", [
            ("select", "Sensing_Date,HourDay,Direction_1,Direction_2"),
            ("Sensor_Name", f"eq.{self.device_id}"),
            ("Sensing_Date", f"gte.{start.isoformat()}"),
            ("Sensing_Date", f"lte.{end.isoformat()}"),
            ("order", "Sensing_Date.asc,HourDay.asc"),
        ])
        if not rows:
            return pd.DataFrame(columns=["ts", "entries", "exits"])
        d = pd.DataFrame(rows)
        return pd.DataFrame({
            "ts": pd.to_datetime(d["Sensing_Date"]) + pd.to_timedelta(d["HourDay"].astype(int), unit="h"),
            "entries": d["Direction_1"].astype(int),
            "exits": d["Direction_2"].astype(int),
        })

    def events_since(self, since_local: pd.Timestamp) -> pd.DataFrame:
        """Raw crossings from door_events since a local time: ts (local), direction."""
        since_utc = since_local.tz_localize(TZ).tz_convert("UTC").isoformat()
        rows = self._get("door_events", [
            ("select", "ts,direction"),
            ("device_id", f"eq.{self.device_id}"),
            ("ts", f"gte.{since_utc}"),
            ("order", "ts.asc"),
        ])
        if not rows:
            return pd.DataFrame(columns=["ts", "direction"])
        d = pd.DataFrame(rows)
        d["ts"] = pd.to_datetime(d["ts"], utc=True, format="ISO8601").dt.tz_convert(TZ).dt.tz_localize(None)
        return d

    def last_event(self) -> pd.Timestamp | None:
        rows = self._get("door_events", [("select", "ts"), ("device_id", f"eq.{self.device_id}"),
                                         ("order", "ts.desc")], limit=1)
        if not rows:
            return None
        return pd.Timestamp(rows[0]["ts"]).tz_convert(TZ).tz_localize(None)

    def forecasts(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        rows = self._get("forecasts", [
            ("select", "target_hour_local,horizon_hours,issued_at,method,is_demo,low_confidence,history_hours,"
                       "is_open_hour,forecast_count,lo80,hi80,ingredient,ingredient_unit,prepare_amount,"
                       "ingredient_placeholder,params_source,model_version,note"),
            ("device_id", f"eq.{self.device_id}"),
            ("target_hour_local", f"gte.{start.isoformat()}"),
            ("target_hour_local", f"lt.{end.isoformat()}"),
            ("order", "target_hour_local.asc"),
        ])
        if not rows:
            return pd.DataFrame(columns=["ts"])
        d = pd.DataFrame(rows)
        d["ts"] = pd.to_datetime(d.pop("target_hour_local"))
        d["issued_at"] = pd.to_datetime(d["issued_at"], utc=True, format="ISO8601").dt.tz_convert(TZ).dt.tz_localize(None)
        return d

    def weather(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        rows = self._get("weather_hourly", [
            ("select", "hour_local,temperature_c,precipitation_mm,weather_code,is_forecast"),
            ("device_id", f"eq.{self.device_id}"),
            ("hour_local", f"gte.{start.isoformat()}"),
            ("hour_local", f"lt.{end.isoformat()}"),
            ("order", "hour_local.asc"),
        ])
        if not rows:
            return pd.DataFrame(columns=["ts", "temperature_c", "precipitation_mm", "weather_code", "is_forecast"])
        d = pd.DataFrame(rows)
        d["ts"] = pd.to_datetime(d.pop("hour_local"))
        return d


# --------------------------------------------------------------------------- sample data
def _weather_code(rng, hour: int) -> int:
    p = rng.random()
    if 13 <= hour <= 18 and p < 0.18:
        return int(rng.choice([61, 63, 80, 95]))
    if p < 0.35:
        return 3
    return int(rng.choice([0, 1, 2]))


class SampleSource:
    """A month of made-up data that looks like a small cafe in Manila."""
    is_sample = True

    def __init__(self, device_id: str = "door-01", days: int = 30, seed: int = 7):
        self.device_id = device_id
        rng = np.random.default_rng(seed)
        now = now_local()
        self.now = now
        start = (now - pd.Timedelta(days=days)).normalize()
        hours = pd.date_range(start, now.floor("h") + pd.Timedelta(hours=48), freq="h")
        profile = np.array([0, 0, 0, 0, 0, 0, 0, 6, 14, 12, 8, 10, 22, 20, 9, 7, 9, 12, 13, 9, 5, 0, 0, 0], float)
        dow = np.array([1.0, 0.95, 1.0, 1.05, 1.2, 1.35, 0.7])

        wcode = np.array([_weather_code(rng, h.hour) for h in hours])
        temp = 27 + 4.5 * np.sin((hours.hour.to_numpy() - 9) / 24 * 2 * np.pi) + rng.normal(0, 0.8, len(hours))
        temp = np.where(np.isin(wcode, [61, 63, 80, 95]), temp - 2.5, temp)
        precip = np.where(wcode == 61, 0.6, np.where(wcode == 80, 1.5, np.where(wcode == 63, 4.0,
                          np.where(wcode == 95, 9.0, 0.0))))
        rain_factor = np.where(np.isin(wcode, [63, 95]), 0.65, np.where(np.isin(wcode, [61, 80]), 0.85, 1.0))
        mu = profile[hours.hour] * dow[hours.dayofweek] * rain_factor
        entries = rng.poisson(mu)
        exits = rng.binomial(entries, 0.97)
        self.all = pd.DataFrame({"ts": hours, "entries": entries, "exits": exits, "mu": mu,
                                 "temperature_c": temp.round(1), "precipitation_mm": precip,
                                 "weather_code": wcode})

        # Forecasts: the true mean with some error, a range that widens with the level.
        f = self.all.copy()
        f["forecast_count"] = np.clip(f["mu"] * rng.normal(1.0, 0.12, len(f)), 0, None).round(2)
        f["lo80"] = np.clip(f["forecast_count"] - 1.28 * np.sqrt(f["forecast_count"] + 1) - 1, 0, None).round(2)
        f["hi80"] = (f["forecast_count"] + 1.28 * np.sqrt(f["forecast_count"] + 1) + 1).round(2)
        f = f[f["ts"] <= now.floor("h") + pd.Timedelta(hours=1)]
        f["horizon_hours"] = np.where(f["ts"] == now.floor("h") + pd.Timedelta(hours=1), 2, 1)
        f["issued_at"] = f["ts"] - pd.Timedelta(minutes=55)
        hist = ((f["ts"] - start) / pd.Timedelta(hours=1)).astype(int)
        f["history_hours"] = hist
        f["method"] = np.where(hist >= 504, "sarimax", np.where(hist >= 72, "sarimax_short_history", "demo_melbourne"))
        f["is_demo"] = f["method"] == "demo_melbourne"
        f["low_confidence"] = f["method"] != "sarimax"
        f["is_open_hour"] = f["ts"].dt.hour.between(7, 20)
        f["ingredient"], f["ingredient_unit"], f["ingredient_placeholder"] = "ingredient1", "g", True
        f["prepare_amount"] = (f["hi80"] * 0.40 * 150).round(1)
        f["params_source"] = "Australia/Melbourne sensor 131"
        f["model_version"] = "sample"
        f["note"] = "Sample data"
        self.fc = f.drop(columns=["entries", "exits", "mu", "temperature_c", "precipitation_mm", "weather_code"])

        # Raw events for the hour in progress.
        cur = self.all[self.all["ts"] == now.floor("h")].iloc[0]
        frac = now.minute / 60
        n_in, n_out = int(round(cur["entries"] * frac)), int(round(cur["exits"] * frac))
        offs = np.sort(rng.uniform(0, max(now.minute, 1) * 60, n_in + n_out))
        dirs = rng.permutation(["in"] * n_in + ["out"] * n_out)
        self.current_events = pd.DataFrame({"ts": [now.floor("h") + pd.Timedelta(seconds=float(s)) for s in offs],
                                            "direction": dirs})

    def hourly(self, start: date, end: date) -> pd.DataFrame:
        a = self.all[(self.all["ts"] < self.now.floor("h"))
                     & (self.all["ts"].dt.date >= start) & (self.all["ts"].dt.date <= end)]
        return a[["ts", "entries", "exits"]].reset_index(drop=True)

    def events_since(self, since_local: pd.Timestamp) -> pd.DataFrame:
        done = self.all[(self.all["ts"] >= since_local) & (self.all["ts"] < self.now.floor("h"))]
        rows = [{"ts": t, "direction": "in"} for t, n in zip(done["ts"], done["entries"]) for _ in range(n)]
        rows += [{"ts": t, "direction": "out"} for t, n in zip(done["ts"], done["exits"]) for _ in range(n)]
        ev = pd.concat([pd.DataFrame(rows, columns=["ts", "direction"]), self.current_events], ignore_index=True)
        return ev.sort_values("ts").reset_index(drop=True)

    def last_event(self) -> pd.Timestamp | None:
        if len(self.current_events):
            return self.current_events["ts"].max()
        done = self.all[(self.all["ts"] < self.now.floor("h")) & (self.all["entries"] > 0)]
        return done["ts"].max() + pd.Timedelta(minutes=40)

    def forecasts(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        return self.fc[(self.fc["ts"] >= start) & (self.fc["ts"] < end)].reset_index(drop=True)

    def weather(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        w = self.all[(self.all["ts"] >= start) & (self.all["ts"] < end)].copy()
        w["is_forecast"] = w["ts"] > self.now
        return w[["ts", "temperature_c", "precipitation_mm", "weather_code", "is_forecast"]].reset_index(drop=True)
