"""Dashboard: choose a store count and radius, see the best locations."""
import folium
import numpy as np
import pandas as pd
import pulp
import streamlit as st
from streamlit_folium import st_folium

GRID_STEP = 0.009  # about 1 km between candidate sites


def distance_km(points, sites):
    dlat = (points[:, None, 0] - sites[None, :, 0]) * 111.0
    dlon = (points[:, None, 1] - sites[None, :, 1]) * 108.5
    return np.sqrt(dlat**2 + dlon**2)


@st.cache_data
def load_orders():
    return pd.read_csv("orders.csv")


@st.cache_data(show_spinner="Finding the best locations...")
def optimize(n_stores, radius_km):
    orders = load_orders()
    points = orders[["lat", "lon"]].to_numpy()

    cells = orders.groupby([(orders.lat / 0.002).round(), (orders.lon / 0.002).round()]).agg(
        lat=("lat", "mean"), lon=("lon", "mean"), demand=("order_id", "size")
    )
    demand = cells["demand"].to_numpy()

    sites = np.array([
        (la, lo)
        for la in np.arange(points[:, 0].min(), points[:, 0].max(), GRID_STEP)
        for lo in np.arange(points[:, 1].min(), points[:, 1].max(), GRID_STEP)
    ])
    covers = distance_km(cells[["lat", "lon"]].to_numpy(), sites) <= radius_km
    useful = covers.any(axis=0)
    sites, covers = sites[useful], covers[:, useful]

    model = pulp.LpProblem("dark_stores", pulp.LpMaximize)
    open_ = pulp.LpVariable.dicts("open", range(len(sites)), cat="Binary")
    served = pulp.LpVariable.dicts("served", range(len(demand)), 0, 1)
    model += pulp.lpSum(int(demand[i]) * served[i] for i in range(len(demand)))
    model += pulp.lpSum(open_.values()) <= n_stores
    for i in range(len(demand)):
        model += served[i] <= pulp.lpSum(open_[j] for j in np.flatnonzero(covers[i]))
    model.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=30))

    chosen = sites[[j for j in range(len(sites)) if open_[j].value() > 0.5]]
    covered = (distance_km(points, chosen) <= radius_km).any(axis=1)
    return chosen, covered


st.set_page_config(page_title="Dark Store Optimizer", layout="wide")
st.title("Dark Store Optimizer: Bangalore")
st.caption("Simulated orders, straight-line distance")

n_stores = st.sidebar.slider("Number of stores", 1, 10, 5)
radius_km = st.sidebar.slider("Delivery radius (km)", 1.0, 4.0, 2.0, 0.5)

orders = load_orders()
chosen, covered = optimize(n_stores, radius_km)

left, middle, right = st.columns(3)
left.metric("Orders covered", f"{covered.mean():.1%}")
middle.metric("Orders not covered", f"{(~covered).sum():,}")
right.metric("Stores used", len(chosen))

city_map = folium.Map(location=[12.93, 77.66], zoom_start=12)
for la, lo, ok in zip(orders.lat, orders.lon, covered):
    folium.CircleMarker(
        [la, lo], radius=2, weight=0, fill=True, fill_opacity=0.5,
        fill_color="green" if ok else "gray",
    ).add_to(city_map)
for n, (la, lo) in enumerate(chosen, 1):
    folium.Circle([la, lo], radius=radius_km * 1000, color="red", fill=False).add_to(city_map)
    folium.Marker([la, lo], tooltip=f"Store {n}", icon=folium.Icon(color="red")).add_to(city_map)

st_folium(city_map, height=550, use_container_width=True, returned_objects=[])