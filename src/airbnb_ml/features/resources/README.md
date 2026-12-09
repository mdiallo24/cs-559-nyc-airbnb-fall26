# Subway station reference

`subway_stations.csv` is a column subset of the MTA "Subway Stations" dataset
(data.ny.gov, ID 39hk-dx4f), retrieved 2026-12-03 from
`https://data.ny.gov/resource/39hk-dx4f.csv`. Columns kept: `gtfs_stop_id`,
`stop_name`, `borough`, `gtfs_latitude` → `latitude`, `gtfs_longitude` → `longitude`.
496 stops including the Staten Island Railway, sorted by stop ID. The SHA-256
is pinned in `geographic.py` and checked on every load.

Limitation: a 2026 snapshot describes 2019 listings. The table holds no listing
or price information, so it cannot leak targets; changes to the station network
between 2019 and 2026 are a stated limitation.
