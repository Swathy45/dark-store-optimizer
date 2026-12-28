# Dark Store Optimizer

Picks dark store locations in Bangalore to cover the most orders within 2 km.

## Results
- 5 optimized stores cover 73.6% of orders (random sites average 21.2%)
- 7 stores cover 90.8%; an 8th adds only 3.1 points

![Coverage chart](coverage.png)

## Run it
    pip install folium pandas numpy "pulp<4" matplotlib
    python generate_orders.py
    python optimize_stores.py
    python plot_coverage.py

## Limitations
Simulated orders, straight-line distance, no rent or running costs.
The chart script uses results recorded from separate optimizer runs.

**Live demo:** https://dark-store-optimizer.streamlit.app/
