# Steiner UAV Connectivity Simulator

UAV swarm connectivity simulator with Steiner MST relay placement.  Implements
a 3-D Gauss-Markov mobility model, unit-weight algebraic connectivity
monitoring (Fiedler value λ₂), and an MST-subdivision Steiner relay heuristic.

## Package layout

```
steiner_uav/
  mobility/    gauss_markov.py   – 3-D Gauss-Markov UAV mobility
  graph/       connectivity.py   – proximity graph + Fiedler λ₂ (unit weights)
  steiner/     mst_heuristic.py  – MST-subdivision Steiner relay placement
  viz/         plot_topology.py  – topology and metrics plots
  simulation/  run_sim.py        – 300-step main loop and experiment runners
```

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

## Running

**Single-seed comparison (seed 42, relay vs no-relay):**

```bash
python -m steiner_uav.simulation.run_sim
```

**Multi-seed statistical comparison (seeds 0–29):**

```python
from steiner_uav.simulation.run_sim import run_comparison_multiseed
run_comparison_multiseed(range(30))
```

**Multi-seed per-condition arrays:**

```python
from steiner_uav.simulation.run_sim import run_multiseed
results = run_multiseed(relay_enabled=True, seeds=range(10))
# keys: mean_conn_ratio, mean_lambda2, near_partition_events, final_relay_travel
```

## Connectivity metric

Edges carry `weight=1` (unit) for the graph Laplacian so that λ₂ is the true
algebraic connectivity bounded by `[0, n]`.  Raw Euclidean distance is stored
as a separate `dist` edge attribute for plotting only.

Near-partition threshold: λ₂ < 0.5 (Cheeger edge-expansion < 0.5, configurable
via `ConnectivityMonitor(near_partition_threshold=...)`).

## Dependencies (pinned)

See `requirements.txt`.  Tested with Python 3.11+.
