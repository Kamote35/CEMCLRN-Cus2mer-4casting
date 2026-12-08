# Customer dashboard

A Streamlit page with what section IV.G of the report asks for:

- customers over time, per hour and per day (Today, Last 7 days, Last 30 days)
- temperature over time
- the weather as a colour-coded strip under the customer chart
- the forecast for this hour and the next one, with the 80% range
- a "prepare this much" amount and a **Retrain model** button

It also warns when no one has been counted for 45 minutes during opening hours, so gaps are flagged.
It reads Supabase with the service-role key, which stays on the Streamlit server. Without Supabase settings it shows
made-up **SAMPLE DATA**.

## Try it on your computer

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

For your real data, copy `dashboard/secrets.toml.example` to `.streamlit/secrets.toml` in the repo root and fill it in.

## Put it online (free): Streamlit Community Cloud

1. share.streamlit.io > sign in with GitHub > **Create app** > this repo, branch `main`, main file `dashboard/app.py`.
2. **Advanced settings > Secrets**: paste `secrets.toml.example` with real values. Set `DASHBOARD_PASSWORD`, or the page is public.
3. Deploy.

## The Retrain model button

It runs `.github/workflows/retrain_model.yml`, which runs `forecast/retrain_on_door_data.py`. The button is grey until
there are 504 hours (3 weeks) of door counts. The script refits the model on the door data, tests it on the last week,
and commits the new `models/*.json` only if they beat the parameters in use. The next hourly forecast uses them.
