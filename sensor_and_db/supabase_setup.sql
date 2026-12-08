-- Run in the Supabase SQL editor. Safe to run again: it skips what already exists
-- and rebuilds the hourly view.
 
-- 1. Raw crossings uploaded by the ESP32 (unchanged) --------------------------
create table if not exists door_events (
  id bigint generated always as identity primary key,
  device_id text not null,
  ts timestamptz not null,                          -- time of the crossing, stored in UTC
  direction text not null check (direction in ('in', 'out')),
  gap_ms integer,                                   -- time between sensor A and B triggers
  unique (device_id, ts)                            -- a retried upload is rejected as a duplicate
);
 
alter table door_events enable row level security;
 
-- The device may only INSERT. It cannot read or change existing rows.
drop policy if exists "device can insert events" on door_events;
create policy "device can insert events"
  on door_events for insert
  to anon
  with check (true);
 
-- 2. One row per counter, for the dataset's Location_ID and Location columns ---
create table if not exists devices (
  device_id   text primary key,                     -- same value as DEVICE_ID in secrets.h
  location_id integer not null unique,              -- -> Location_ID
  location    text                                  -- -> Location, e.g. '14.5995, 120.9842'
);
 
alter table devices enable row level security;     -- no anon policy: the device key can't read it
 
-- 3. Hourly counts in the exact Melbourne dataset format -----------------------
-- ID, Location_ID, Sensing_Date, HourDay, Direction_1, Direction_2,
-- Total_of_Directions, Sensor_Name, Location
-- * Philippine time (Asia/Manila, UTC+8, no daylight saving).
-- * One row for EVERY hour from each device's first event up to the last
--   completed hour, with zeros when nobody crossed (SARIMAX needs those).
-- * Direction_1 = entries ('in'), Direction_2 = exits ('out').
-- * ID copies the dataset's pattern: Location_ID, HourDay, then YYYYMMDD
--   (e.g. location 1, hour 10, 2026-12-01 -> 11020261201).
drop view if exists hourly_entries_weather;   -- depends on hourly_entries; rebuilt in section 7
drop view if exists hourly_entries;
 
create view hourly_entries as
with hourly as (
  select
    device_id,
    date_trunc('hour', ts at time zone 'Asia/Manila') as hour_local,
    count(*) filter (where direction = 'in')  as entries,
    count(*) filter (where direction = 'out') as exits
  from door_events
  group by 1, 2
),
span as (
  select device_id, min(hour_local) as first_hour
  from hourly
  group by device_id
),
all_hours as (
  select s.device_id, g.hour_local
  from span s
  cross join lateral generate_series(
    s.first_hour,
    date_trunc('hour', now() at time zone 'Asia/Manila') - interval '1 hour',
    interval '1 hour'
  ) as g(hour_local)
)
select
  (coalesce(d.location_id, 0)::text
     || extract(hour from a.hour_local)::int::text
     || to_char(a.hour_local, 'YYYYMMDD'))::bigint      as "ID",
  d.location_id                                          as "Location_ID",
  a.hour_local::date                                     as "Sensing_Date",
  extract(hour from a.hour_local)::int                   as "HourDay",
  coalesce(h.entries, 0)::int                            as "Direction_1",
  coalesce(h.exits, 0)::int                              as "Direction_2",
  (coalesce(h.entries, 0) + coalesce(h.exits, 0))::int   as "Total_of_Directions",
  a.device_id                                            as "Sensor_Name",
  d.location                                             as "Location"
from all_hours a
left join hourly  h on h.device_id = a.device_id and h.hour_local = a.hour_local
left join devices d on d.device_id = a.device_id;
 
-- Make the view obey the tables' row-level security, so the device key cannot read it.
alter view hourly_entries set (security_invoker = on);
 
-- 4. Register your counter once (edit the values, then run) --------------------
-- insert into devices (device_id, location_id, location)
-- values ('door-01', 1, '14.5995, 120.9842')
-- on conflict (device_id) do update
--   set location_id = excluded.location_id, location = excluded.location;
 
-- 5. Hourly forecasts written by the forecast job ------------------------------
-- Filled once an hour by forecast/forecast_next_hour.py (GitHub Actions), which
-- connects with the service-role key. The service role skips row-level security,
-- so no insert/update policy is needed, and the device's anon key cannot write here.
-- One row per device and forecast hour; a later run replaces an earlier one.
create table if not exists forecasts (
  device_id                text        not null,
  target_hour              timestamptz not null,   -- start of the forecast hour
  target_hour_local        timestamp   not null,   -- same hour in Asia/Manila time
  horizon_hours            integer     not null,   -- 1 = the hour in progress, 2 = the next one
  issued_at                timestamptz not null default now(),
  method                   text        not null
    check (method in ('sarimax', 'sarimax_short_history', 'demo_melbourne')),
  is_demo                  boolean     not null,   -- true: Melbourne replay, not your door
  low_confidence           boolean     not null,   -- true: demo, short history
  history_hours            integer     not null,   -- door hours available to the model
  last_observed_hour_local timestamp,
  is_open_hour             boolean     not null,
  forecast_count           real        not null,   -- expected entries in the hour
  lo80                     real        not null,   -- 80% range, lower end
  hi80                     real        not null,   -- 80% range, upper end
  ingredient               text,
  ingredient_unit          text,
  prepare_amount           real,                   -- "prepare this much", from hi80
  ingredient_placeholder   boolean     not null default true,
  temperature_c            real,                   -- Open-Meteo forecast for the hour
  precipitation_mm         real,
  weather_code             integer,
  params_source            text,                   -- where the model parameters came from
  model_version            text,
  note                     text,
  primary key (device_id, target_hour)
);

create index if not exists forecasts_target_hour_idx on forecasts (target_hour desc);

alter table forecasts enable row level security;

-- Signed-in dashboard users may read forecasts. Nobody but the service role can write.
drop policy if exists "signed-in users can read forecasts" on forecasts;
create policy "signed-in users can read forecasts"
  on forecasts for select
  to authenticated
  using (true);

-- If the dashboard will read with the public (anon) key instead of a login, run this too.
-- Forecasts then become readable by anyone who has that key, including the ESP32's.
-- drop policy if exists "anyone can read forecasts" on forecasts;
-- create policy "anyone can read forecasts"
--   on forecasts for select
--   to anon
--   using (true);

-- 6. Hourly weather at each counter, from Open-Meteo ----------------------------
-- Filled by the same hourly job (service-role key): every run saves the last 2 days
-- and the next 2 days, so a missed run is filled in later. Run the workflow once with
-- "backfill weather" ticked to fill everything since the counter's first event.
-- Past hours are replaced by newer values on each run; is_forecast marks hours that
-- were still in the future when they were saved.
create table if not exists weather_hourly (
  device_id        text      not null,
  hour_local       timestamp not null,          -- start of the hour, Asia/Manila time
  temperature_c    real,                        -- Open-Meteo temperature_2m
  precipitation_mm real,                        -- Open-Meteo precipitation
  weather_code     integer,                     -- WMO weather code
  is_forecast      boolean   not null,
  source           text      not null,          -- 'open-meteo forecast' or 'open-meteo archive'
  lat              double precision,
  lon              double precision,
  fetched_at       timestamptz not null default now(),
  primary key (device_id, hour_local)
);

alter table weather_hourly enable row level security;

drop policy if exists "signed-in users can read weather" on weather_hourly;
create policy "signed-in users can read weather"
  on weather_hourly for select
  to authenticated
  using (true);

-- 7. Hourly counts with their weather, for retraining on door data -------------
-- Same rows and columns as hourly_entries, plus the notebook's weather columns.
drop view if exists hourly_entries_weather;

create view hourly_entries_weather as
select
  e.*,
  w.temperature_c    as temperature_2m,
  w.precipitation_mm as precipitation,
  w.weather_code
from hourly_entries e
left join weather_hourly w
  on w.device_id = e."Sensor_Name"
 and w.hour_local = e."Sensing_Date" + make_interval(hours => e."HourDay");

alter view hourly_entries_weather set (security_invoker = on);

-- 8. Table privileges --------------------------------------------------------
-- Newer Supabase projects do not grant API roles access to new tables, so the
-- policies above have no effect until these run. Each grant is still limited by
-- row-level security. Without them the forecast job gets "permission denied" (403).
grant usage on schema public to anon, authenticated, service_role;

-- Forecast job (service-role key): read door data, write forecasts and weather
grant select, insert, update, delete on door_events, devices, forecasts, weather_hourly to service_role;
grant select on hourly_entries, hourly_entries_weather to service_role;
grant usage, select on all sequences in schema public to service_role;

-- ESP32 (publishable key): add door events only
grant insert on door_events to anon;

-- Signed-in dashboard users: read forecasts and weather
grant select on forecasts, weather_hourly to authenticated;
