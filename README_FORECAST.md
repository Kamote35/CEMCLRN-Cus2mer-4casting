# Hourly forecast pipeline: files to add to the repo

Copy each file to the same path in the repo (CEMCLRN-Cus2mer-4casting). The folders here match the repo.

| File | New or changed | What it is |
|---|---|---|
| `forecast/forecast_next_hour.py` | new | The hourly forecast script |
| `forecast/settings.json` | new | Live settings: device, open hours, ingredient amounts (placeholders) |
| `forecast/requirements.txt` | new | Python packages for the script |
| `forecast/README.md` | new | How the job works and what each `method` means |
| `.github/workflows/hourly_forecast.yml` | new | Runs the script at :05 every hour. Note the folder starts with a dot |
| `models/sarimax_melbourne_params.json` | new | Saved model parameters (small JSON instead of the 261 MB pickle) |
| `sensor_and_db/supabase_setup.sql` | changed | Adds sections 5 to 7: the `forecasts` and `weather_hourly` tables and the `hourly_entries_weather` view. Replace the old file |
| `notebooks/CEMCLRN_model_trainingv3.ipynb` | changed | Section 13: `load_door_hourly` replaces `door_events_to_hourly` and also returns the weather. Replace the old file |

`hourly-forecast-pipeline.patch` holds the same changes as two git commits, if you prefer
`git am hourly-forecast-pipeline.patch` over copying files.

## Setup after the files are in the repo (on the main branch)

1. Run `sensor_and_db/supabase_setup.sql` again in the Supabase SQL editor. It is safe to re-run and adds `forecasts`,
   `weather_hourly` and the `hourly_entries_weather` view.
2. GitHub > Settings > Secrets and variables > Actions > New repository secret:
   - `SUPABASE_URL`: e.g. `https://xxxx.supabase.co`
   - `SUPABASE_SERVICE_ROLE_KEY`: Supabase > Project Settings > API Keys > the secret key (not the publishable one).
     Never put this key in the ESP32 sketch, the dashboard, or any file in the repo.
3. Optional: a repository variable `DEVICE_ID` if the counter is not `door-01`.
4. GitHub > Actions > Hourly forecast > Run workflow (tick "dry run" first to only print). After that it runs every hour by itself.
5. Run the workflow once more with "backfill weather" ticked, so every door hour since the first event gets its weather.
   After that, each hourly run keeps the weather up to date (it re-saves the last 2 days, so a missed run fills itself in).

Until there are 72 hours of door counts, rows are `demo_melbourne` with `is_demo = true`; from 72 h to 3 weeks they are
`low_confidence`; after 3 weeks they are normal `sarimax` forecasts.
