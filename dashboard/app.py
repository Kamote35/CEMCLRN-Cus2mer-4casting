"""CEMCLRN customer dashboard (Streamlit), following section IV.G of the project report.

Shows:
  * customers over time, hourly and daily,
  * temperature over time,
  * the weather condition as a colour-coded strip under the customer chart,
  * the forecast for this hour and the next one, with the 80% range,
  * a "prepare this much" suggestion and a button to retrain the model.

Run locally:   streamlit run dashboard/app.py
Without Supabase settings it shows made-up SAMPLE DATA.
"""
from __future__ import annotations

import os
from datetime import timedelta

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

from data import SampleSource, SupabaseSource, now_local

st.set_page_config(page_title="CEMCLRN customer dashboard", layout="wide")

MIN_RETRAIN_HOURS = 504      # 3 weeks of door counts, same as settings.json
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
WEATHER = [  # (group, label, colour), groups as in the training notebook
    ("clear", "Clear", "#f2a600"),
    ("cloudy", "Cloudy / fog", "#a3a3a3"),
    ("light_rain", "Light rain", "#84b9f3"),
    ("heavy_rain", "Heavy rain", "#1b64be"),
    ("thunderstorm", "Thunderstorm", "#6a4ce2"),
]


def clock(t) -> str:
    """'9:05 AM' style time. strftime's %-I (no leading zero) fails on Windows."""
    return f"{t:%I:%M %p}".lstrip("0")


def weather_group(code) -> str | None:
    if pd.isna(code):
        return None
    code = int(code)
    if code <= 2:                                    return "clear"
    if code in (63, 65, 81, 82, 66, 67):             return "heavy_rain"
    if 51 <= code <= 61 or code == 80:               return "light_rain"
    if code >= 95:                                   return "thunderstorm"
    return "cloudy"


def secret(name: str, default: str | None = None) -> str | None:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:            # no secrets file
        pass
    return os.environ.get(name, default)


@st.cache_resource
def source():
    url, key = secret("SUPABASE_URL"), secret("SUPABASE_SERVICE_ROLE_KEY")
    device = secret("DEVICE_ID", "door-01")
    return SupabaseSource(url, key, device) if url and key else SampleSource(device)


@st.cache_data(ttl=60, show_spinner=False)
def load(start: pd.Timestamp, end: pd.Timestamp, now: pd.Timestamp) -> pd.DataFrame:
    """One row per hour: entries (current hour = so far), forecast, temperature, weather."""
    src = source()
    f = pd.DataFrame(index=pd.date_range(start, end, freq="h", inclusive="left"))
    h = src.hourly(start.date(), (end - timedelta(hours=1)).date())
    f["entries"] = h.set_index("ts")["entries"] if len(h) else None
    if start <= now.floor("h") < end:
        ev = src.events_since(now.floor("h"))
        f.loc[now.floor("h"), "entries"] = int((ev["direction"] == "in").sum())
    fc = src.forecasts(start, end)
    for c in ["forecast_count", "lo80", "hi80"]:
        f[c] = fc.set_index("ts")[c] if len(fc) else None
    w = src.weather(start, end)
    f["temperature_c"] = w.set_index("ts")["temperature_c"] if len(w) else None
    f["weather_code"] = w.set_index("ts")["weather_code"] if len(w) else None
    return f


def chart(f: pd.DataFrame, now: pd.Timestamp) -> go.Figure:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.62, 0.26, 0.12],
                        subplot_titles=("Customers per hour", "Temperature (°C)", "Weather"))
    x = f.index + timedelta(minutes=30)
    fig.add_trace(go.Bar(x=x, y=f["entries"], name="Customers", marker_color=BLUE), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=f["hi80"], line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=f["lo80"], line=dict(width=0), fill="tonexty", fillcolor="rgba(244,114,48,0.18)",
                             name="80% range", hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=f["forecast_count"], name="Forecast", mode="lines+markers",
                             line=dict(color=ORANGE, width=2), marker=dict(size=5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=f["temperature_c"], name="Temperature", showlegend=False,
                             line=dict(color=GRAY, width=2)), row=2, col=1)
    groups = f["weather_code"].map(weather_group)
    for key, label, color in WEATHER:
        m = (groups == key).to_numpy()
        if m.any():
            fig.add_trace(go.Bar(x=x[m], y=[1] * int(m.sum()), width=3_600_000, name=label, marker_color=color,
                                 hovertemplate=label + "<extra></extra>"), row=3, col=1)
    fig.add_vline(x=now, line=dict(color="gray", width=1, dash="dot"))
    fig.update_layout(height=600, barmode="overlay", bargap=0.15, hovermode="x unified",
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=1.08, x=0, traceorder="normal"))
    fig.update_yaxes(visible=False, row=3, col=1)
    for a in fig.layout.annotations:
        a.update(x=0, xanchor="left")
    return fig


def forecast_cards(now: pd.Timestamp):
    fc = source().forecasts(now.floor("h"), now.floor("h") + timedelta(hours=2))
    if fc.empty:
        st.info("No forecast yet. The hourly forecast job runs at 5 minutes past each hour.")
        return None
    for col, (_, r) in zip(st.columns(2), fc.iterrows()):
        with col.container(border=True):
            t = r["ts"]
            st.markdown(f"**{clock(t)} to {clock(t + timedelta(hours=1))}**")
            a, b = st.columns(2)
            a.metric("Expected customers", f"{r['forecast_count']:.0f}")
            amount = "Closed" if not r["is_open_hour"] else f"{r['prepare_amount']:,.0f} {r['ingredient_unit']}"
            b.metric(f"Prepare {r['ingredient']}", amount,
                     help="Upper end of the 80% range × order share × amount per dish (settings.json).")
            st.caption(f"80% range: {r['lo80']:.0f} to {r['hi80']:.0f} customers"
                       + (" · demo (Melbourne data)" if r["is_demo"] else
                          " · low confidence" if r["low_confidence"] else ""))
    return fc.iloc[-1]


def retrain_button(history_hours: int):
    token, repo = secret("GITHUB_TOKEN"), secret("GITHUB_REPO")
    ready = bool(token and repo) and history_hours >= MIN_RETRAIN_HOURS
    if st.button("Retrain model", disabled=not ready):
        r = requests.post(f"https://api.github.com/repos/{repo}/actions/workflows/retrain_model.yml/dispatches",
                          headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
                          json={"ref": secret("GITHUB_BRANCH", "main")}, timeout=20)
        if r.status_code == 204:
            st.success(f"Retraining started. Follow it at github.com/{repo}/actions.")
        else:
            st.error(f"GitHub refused: HTTP {r.status_code} {r.text[:200]}")
    if not (token and repo):
        st.caption("Add GITHUB_TOKEN and GITHUB_REPO to the secrets to turn this on.")
    else:
        st.caption(f"Door data: {history_hours} of the {MIN_RETRAIN_HOURS} hours needed to retrain.")


# --------------------------------------------------------------------------- page
password = secret("DASHBOARD_PASSWORD")
if password and not st.session_state.get("ok"):
    if st.text_input("Password", type="password") == password:
        st.session_state["ok"] = True
        st.rerun()
    st.stop()

now = now_local()
st.title("CEMCLRN customer dashboard")
if source().is_sample:
    st.info("SAMPLE DATA: made-up numbers. Add the Supabase settings to the secrets to show your door.")

last = source().last_event()
if last is not None and 7 <= now.hour <= 20 and now - last > timedelta(minutes=45):
    st.warning(f"No customers counted since {clock(last)}. Check that the counter is online.")

st.subheader("Forecast")
latest = forecast_cards(now)

period = st.segmented_control("Period", ["Today", "Last 7 days", "Last 30 days"], default="Today")
days = {"Today": 1, "Last 7 days": 7, "Last 30 days": 30}[period or "Today"]
start = now.normalize() - timedelta(days=days - 1)
end = max(now.normalize() + timedelta(days=1), now.floor("h") + timedelta(hours=2))
f = load(start, end, now.floor("min"))
st.plotly_chart(chart(f, now), width="stretch")

if days > 1:
    st.subheader("Customers per day")
    st.bar_chart(f["entries"].groupby(f.index.strftime("%b %d")).sum().reindex(pd.unique(f.index.strftime("%b %d"))),
                 color=BLUE, height=250)
else:
    st.metric("Customers today", f"{f['entries'].sum():,.0f}")

st.subheader("Model")
retrain_button(int(latest["history_hours"]) if latest is not None else 0)
