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
 