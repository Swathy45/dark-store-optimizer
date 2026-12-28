"""Generate simulated quick-commerce orders in Bangalore and map them."""
import folium
import numpy as np
import pandas as pd

N_ORDERS = 5000
rng = np.random.default_rng(42)  # fixed seed: same data every run

# name: (latitude, longitude, share of demand). Coordinates are approximate,
# shares are made up.
HOTSPOTS = {
    "Koramangala": (12.935, 77.624, 0.18),
    "HSR Layout": (12.912, 77.639, 0.16),
    "Indiranagar": (12.972, 77.641, 0.14),
    "Whitefield": (12.970, 77.750, 0.14),
    "Marathahalli": (12.959, 77.697, 0.12),
    "BTM Layout": (12.917, 77.610, 0.10),
    "Jayanagar": (12.925, 77.594, 0.08),
    "Electronic City": (12.845, 77.660, 0.08),
}

# Relative order volume for each hour 0-23, with morning and evening peaks
HOUR_WEIGHTS = np.array(
    [1, 1, 1, 1, 1, 2, 4, 7, 8, 7, 5, 4, 5, 5, 4, 4, 5, 7, 9, 10, 10, 8, 5, 3],
    dtype=float,
)

names = list(HOTSPOTS)
lats, lons, shares = map(np.array, zip(*HOTSPOTS.values()))
area = rng.choice(len(names), size=N_ORDERS, p=shares / shares.sum())
hour = rng.choice(24, size=N_ORDERS, p=HOUR_WEIGHTS / HOUR_WEIGHTS.sum())

orders = pd.DataFrame({
    "order_id": np.arange(1, N_ORDERS + 1),
    "area": np.array(names)[area],
    # 0.008 degrees is roughly 900 m of spread around each centre
    "lat": rng.normal(lats[area], 0.008).round(6),
    "lon": rng.normal(lons[area], 0.008).round(6),
    "timestamp": pd.Timestamp("2026-11-01")
    + pd.to_timedelta(rng.integers(0, 30, N_ORDERS), unit="D")
    + pd.to_timedelta(hour, unit="h")
    + pd.to_timedelta(rng.integers(0, 60, N_ORDERS), unit="m"),
})
orders.to_csv("orders.csv", index=False)

city_map = folium.Map(location=[12.93, 77.66], zoom_start=12)
for row in orders.itertuples():
    folium.CircleMarker(
        [row.lat, row.lon], radius=2, weight=0, fill=True, fill_opacity=0.5
    ).add_to(city_map)
city_map.save("orders_map.html")

print(orders["area"].value_counts())