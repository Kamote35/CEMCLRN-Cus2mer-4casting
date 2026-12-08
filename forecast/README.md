# Hourly forecast job

`forecast_next_hour.py` runs every hour on GitHub Actions (`.github/workflows/hourly_forecast.yml`).
It reads the door's hourly entries from the Supabase view `hourly_entries`, applies the saved
SARIMAX parameters (`models/sarimax_melbourne_params.json` + `models/model_config.json`) without
re-fitting, and saves the forecast for the hour in progress and the next hour to the `forecasts` table.

## One-time setup

1. Run `sensor_and_db/supabase_setup.sql` again in the Supabase SQL editor. It adds the `forecasts` table.
2. In GitHub, go to **Settings > Secrets and variables > Actions** and add two repository secrets:
   - `SUPABASE_URL`: your project URL, e.g. `https://xxxx.supabase.co`
   - `SUPABASE_SERVICE_ROLE_KEY`: Supabase > Project Settings > API Keys > the **secret** (service-role) key.
     Never put this key in the ESP32 sketch, the dashboard or any file in the repo.
3. Optional: add a repository **variable** `DEVICE_ID` if your counter is not `door-01`.
4. Open **Actions > Hourly forecast > Run workflow** once to check it (tick "dry run" to only print).

## What the rows mean

| `method` | When | Use it for |
|---|---|---|
| `sarimax` | 3+ weeks (504 h) of door counts | the real forecast |
| `sarimax_short_history` | 72 to 503 h | a rough forecast; `low_confidence` is true |
| `demo_melbourne` | under 72 h | a demo only: Melbourne foot traffic x 0.05, same weekday and hour; `is_demo` is true |

The parameters were fitted on Melbourne sensor 131 until you retrain on door data (notebook section 13),
so every row also says `params_source`.

`prepare_amount` = upper end of the 80% range x `order_share` x `amount_per_dish` from `settings.json`.
Those two numbers are placeholders (`ingredient_placeholder` is true) until the restaurant supplies real ones.

## Running it yourself

```bash
pip install -r forecast/requirements.txt
SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... python forecast/forecast_next_hour.py --dry-run
python forecast/forecast_next_hour.py --history-csv hourly_entries.csv --dry-run   # offline, from a CSV export
```
