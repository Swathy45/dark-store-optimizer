"""Pick dark store sites that cover the most orders (maximal covering problem)."""
import sys
import folium
import numpy as np
import pandas as pd
import pulp


N_STORES = int(sys.argv[1]) if len(sys.argv) > 1 else 5
RADIUS_KM = 2.0
GRID_STEP = 0.009  # about 1 km between candidate sites


def distance_km(points, sites):
    """Straight-line distance from every point to every site (fine within a city)."""
    dlat = (points[:, None, 0] - sites[None, :, 0]) * 111.0
    dlon = (points[:, None, 1] - sites[None, :, 1]) * 108.5  # km per degree at Bangalore
    return np.sqrt(dlat**2 + dlon**2)


orders = pd.read_csv("orders.csv")
points = orders[["lat", "lon"]].to_numpy()

# Merge nearby orders into ~200 m cells so the solver has less to do
cells = orders.groupby([(orders.lat / 0.002).round(), (orders.lon / 0.002).round()]).agg(
    lat=("lat", "mean"), lon=("lon", "mean"), demand=("order_id", "size")
)
demand_xy = cells[["lat", "lon"]].to_numpy()
demand = cells["demand"].to_numpy()

# Candidate sites on a grid, keeping only those that can reach some demand
sites = np.array([
    (la, lo)
    for la in np.arange(points[:, 0].min(), points[:, 0].max(), GRID_STEP)
    for lo in np.arange(points[:, 1].min(), points[:, 1].max(), GRID_STEP)
])
covers = distance_km(demand_xy, sites) <= RADIUS_KM
useful = covers.any(axis=0)
sites, covers = sites[useful], covers[:, useful]

# Model: open[j] = build a store at site j, served[i] = demand cell i is covered
model = pulp.LpProblem("dark_stores", pulp.LpMaximize)
open_ = pulp.LpVariable.dicts("open", range(len(sites)), cat="Binary")
served = pulp.LpVariable.dicts("served", range(len(demand)), 0, 1)

model += pulp.lpSum(int(demand[i]) * served[i] for i in range(len(demand)))
model += pulp.lpSum(open_.values()) <= N_STORES
for i in range(len(demand)):
    model += served[i] <= pulp.lpSum(open_[j] for j in np.flatnonzero(covers[i]))

model.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=120))
chosen = sites[[j for j in range(len(sites)) if open_[j].value() > 0.5]]


def coverage(stores):
    """Share of individual orders within RADIUS_KM of any store."""
    return (distance_km(points, stores) <= RADIUS_KM).any(axis=1).mean()


# Baseline: average of 200 random choices from the same candidate sites
rng = np.random.default_rng(0)
random_cov = np.mean([
    coverage(sites[rng.choice(len(sites), N_STORES, replace=False)]) for _ in range(200)
])
print(f"Optimized coverage: {coverage(chosen):.1%}")
print(f"Random coverage:    {random_cov:.1%}")

city_map = folium.Map(location=[12.93, 77.66], zoom_start=12)
for la, lo in points:
    folium.CircleMarker([la, lo], radius=2, weight=0, fill=True, fill_opacity=0.4).add_to(city_map)
for n, (la, lo) in enumerate(chosen, 1):
    folium.Circle([la, lo], radius=RADIUS_KM * 1000, color="red", fill=True, fill_opacity=0.08).add_to(city_map)
    folium.Marker([la, lo], tooltip=f"Store {n}", icon=folium.Icon(color="red")).add_to(city_map)
    print(f"Store {n}: {la:.4f}, {lo:.4f}")
city_map.save("stores_map.html")
import matplotlib.pyplot as plt

stores = [3, 4, 5, 6, 7, 8]
optimized = [51.3, 63.8, 73.6, 83.7, 90.8, 93.9]
random_pick = [12.8, 18.5, 21.2, 25.7, 27.9, 32.1]

plt.plot(stores, optimized, marker="o", label="Optimized")
plt.plot(stores, random_pick, marker="o", label="Random")
plt.xlabel("Number of stores")
plt.ylabel("Orders within 2 km (%)")
plt.title("Coverage on simulated Bangalore orders")
plt.ylim(0, 100)
plt.legend()
plt.savefig("coverage.png", dpi=200)