"""
viz/plot_topology.py
====================
UAV network topology visualisation utilities.

Provides a single public function ``plot_topology`` that renders the current
proximity graph, mission drone positions, and Steiner relay points in a 2-D
top-down view (XY plane).  Relay drones are highlighted in red so they are
immediately distinguishable from mission drones (blue nodes).

Colour conventions
------------------
* **Blue circles**  – mission drones (terminals)
* **Red diamonds**  – Steiner relay drones
* **Grey edges**    – active communication links (within tx_range)
* **Red dashed**    – edges between mission drones and their nearest relay
"""

from __future__ import annotations

import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")   # headless backend – safe for servers without a display
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.axes import Axes


def plot_topology(
    G: nx.Graph,
    mission_positions: np.ndarray,
    relay_positions: np.ndarray | None = None,
    ax: Axes | None = None,
    title: str = "UAV Network Topology",
    tx_range: float = 150.0,
    show_relay_links: bool = True,
) -> Axes:
    """
    Visualise the UAV proximity graph with optional Steiner relay points.

    The graph is projected onto the XY plane (top-down view).  Node labels
    show the drone index.  Edge width is inversely proportional to link
    distance to give an intuitive sense of link quality.

    Parameters
    ----------
    G : nx.Graph
        Proximity graph of mission drones, as produced by
        ``ConnectivityMonitor.build_graph``.
    mission_positions : ndarray, shape (n, 3)
        3-D positions of the n mission drones.
    relay_positions : ndarray, shape (k, 3) or None
        3-D positions of Steiner relay drones.  Pass None (or an empty array)
        when no relays are deployed.
    ax : matplotlib Axes or None
        Axes object to draw into.  A new figure/axes pair is created if None.
    title : str
        Title string for the subplot.
    tx_range : float
        Transmission range in metres, used to draw relay link edges.
    show_relay_links : bool
        If True, draw dashed red lines between relay drones and the mission
        drones they connect.

    Returns
    -------
    matplotlib.axes.Axes
        The axes containing the rendered topology.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))

    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")

    # ── Draw mission-drone proximity graph edges ─────────────────────────────
    if G.number_of_edges() > 0:
        for u, v, data in G.edges(data=True):
            d = data.get("dist", tx_range)   # raw distance for visual line width
            lw = max(0.4, 2.5 * (1.0 - d / tx_range))
            x_vals = [mission_positions[u, 0], mission_positions[v, 0]]
            y_vals = [mission_positions[u, 1], mission_positions[v, 1]]
            ax.plot(x_vals, y_vals, color="#9db8d2", linewidth=lw, zorder=1)

    # ── Draw mission drones ──────────────────────────────────────────────────
    ax.scatter(
        mission_positions[:, 0],
        mission_positions[:, 1],
        c="#2563eb",          # blue
        s=120,
        marker="o",
        zorder=3,
        edgecolors="white",
        linewidths=0.8,
        label="Mission drone",
    )

    # Label each mission drone with its index
    for i, pos in enumerate(mission_positions):
        ax.annotate(
            str(i),
            xy=(pos[0], pos[1]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
            color="#1e3a5f",
            zorder=4,
        )

    # ── Draw Steiner relay drones ────────────────────────────────────────────
    if relay_positions is not None and len(relay_positions) > 0:
        ax.scatter(
            relay_positions[:, 0],
            relay_positions[:, 1],
            c="#dc2626",       # red
            s=160,
            marker="D",        # diamond
            zorder=3,
            edgecolors="white",
            linewidths=0.8,
            label="Steiner relay",
        )

        # Relay drone index labels (offset to avoid overlap with the marker)
        for j, rpos in enumerate(relay_positions):
            ax.annotate(
                f"R{j}",
                xy=(rpos[0], rpos[1]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=7,
                color="#7f1d1d",
                zorder=4,
            )

        # Optional: draw relay→mission links for nodes within tx_range
        if show_relay_links:
            for rpos in relay_positions:
                for mpos in mission_positions:
                    d = float(np.linalg.norm(rpos[:2] - mpos[:2]))
                    if d <= tx_range:
                        ax.plot(
                            [rpos[0], mpos[0]],
                            [rpos[1], mpos[1]],
                            color="#dc2626",
                            linewidth=0.7,
                            linestyle="--",
                            alpha=0.5,
                            zorder=2,
                        )

    # ── Legend ───────────────────────────────────────────────────────────────
    legend_handles = [
        mpatches.Patch(color="#2563eb", label="Mission drone"),
        mpatches.Patch(color="#dc2626", label="Steiner relay"),
        mpatches.Patch(color="#9db8d2", label="Comm. link"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8)

    ax.grid(True, linestyle=":", alpha=0.4)
    return ax


def plot_metrics(
    timesteps: list[int],
    fiedler_values: list[float],
    conn_ratios: list[float],
    relay_counts: list[int],
    relay_distances: list[float],
    save_path: str | None = None,
) -> plt.Figure:
    """
    Plot simulation time-series metrics in a 2×2 grid.

    Panels
    ------
    1. Fiedler value λ₂ over time (with near-partition threshold line).
    2. Pairwise connectivity ratio over time.
    3. Relay drone count over time.
    4. Cumulative relay travel distance over time.

    Parameters
    ----------
    timesteps : list[int]
        Simulation step indices.
    fiedler_values : list[float]
        λ₂ values recorded at each timestep.
    conn_ratios : list[float]
        Connectivity ratio recorded at each timestep.
    relay_counts : list[int]
        Number of relay drones active at each timestep.
    relay_distances : list[float]
        Cumulative relay travel distance at each timestep.
    save_path : str or None
        If provided, the figure is saved to this path; otherwise returned.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        "Steiner UAV Simulation – Performance Metrics",
        fontsize=14,
        fontweight="bold",
    )

    t = timesteps

    # Panel 1 – Fiedler value
    ax = axes[0, 0]
    ax.plot(t, fiedler_values, color="#2563eb", linewidth=1.4, label="λ₂")
    ax.axhline(
        y=0.05,
        color="#dc2626",
        linewidth=1.0,
        linestyle="--",
        label="Near-partition threshold",
    )
    ax.set_title("Algebraic Connectivity (Fiedler value λ₂)")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("λ₂")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.4)

    # Panel 2 – Connectivity ratio
    ax = axes[0, 1]
    ax.plot(t, conn_ratios, color="#16a34a", linewidth=1.4)
    ax.set_ylim(0, 1.05)
    ax.set_title("Pairwise Connectivity Ratio")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Ratio")
    ax.grid(True, linestyle=":", alpha=0.4)

    # Panel 3 – Relay count
    ax = axes[1, 0]
    ax.step(t, relay_counts, color="#7c3aed", linewidth=1.4, where="post")
    ax.set_title("Steiner Relay Drone Count")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Number of relays")
    ax.grid(True, linestyle=":", alpha=0.4)

    # Panel 4 – Cumulative relay travel distance
    ax = axes[1, 1]
    ax.plot(t, relay_distances, color="#b45309", linewidth=1.4)
    ax.set_title("Cumulative Relay Travel Distance")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Distance (m)")
    ax.grid(True, linestyle=":", alpha=0.4)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[viz] Metrics plot saved → {save_path}")

    return fig
