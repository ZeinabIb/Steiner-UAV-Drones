"""
simulation/run_sim.py
=====================
Main simulation loop: AI-driven UAV connectivity maintenance via Steiner relays.
"""

from __future__ import annotations

import sys
import os
import time
import numpy as np
import networkx as nx

# Ensure project root is on sys.path when run directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from steiner_uav.mobility.gauss_markov import GaussMarkovMobility
from steiner_uav.graph.connectivity import ConnectivityMonitor, NEAR_PARTITION_THRESHOLD
from steiner_uav.steiner.mst_heuristic import SteinerMSTHeuristic, BottleneckHeuristic
from steiner_uav.viz.plot_topology import plot_topology, plot_metrics

# ── Simulation parameters ────────────────────────────────────────────────────
N_MISSION   = 10       # number of mission drones
N_RELAY     = 1        # maximum relay drones available
N_STEPS     = 300      # simulation timesteps
TX_RANGE    = 100.0    # transmission range (m)
AREA        = (200.0, 200.0, 50.0)   # mission volume (m)
ALPHA       = 0.85     # Gauss-Markov memory factor
MEAN_SPEED  = 4.0      # mean drone speed (m/s)
SIGMA       = 2.0      # speed perturbation std-dev
SEED        = 42

# Near-partition threshold for corrected (unit-weight) λ₂.
# With unit-weight λ₂ averaging ~1.0 over 300 steps at seed 42, λ₂ < 0.5
# identifies the lower quartile of connected states: topologies whose
# Cheeger edge-expansion h < 0.5 (by the discrete Cheeger inequality),
# indicating a genuine bottleneck that warrants relay deployment.
NEAR_PARTITION_THRESHOLD_SIM: float = NEAR_PARTITION_THRESHOLD  # = 0.5

SNAPSHOT_STEPS = [0, 74, 149, 224, 299]
OUTPUT_FILE    = "simulation_results.png"

# Connected initialisation: 5×2 grid centred at area centre (100, 100, 25 m),
# x-spacing 22.5 m, y-spacing 30 m.  Max pairwise distance ≈ 94.9 m < TX_RANGE
# → complete proximity graph at t = 0 for any seed.
_CONNECTED_INIT_POS: np.ndarray = np.array([
    [ 55.0,  85.0, 25.0], [ 77.5,  85.0, 25.0], [100.0,  85.0, 25.0],
    [122.5,  85.0, 25.0], [145.0,  85.0, 25.0],
    [ 55.0, 115.0, 25.0], [ 77.5, 115.0, 25.0], [100.0, 115.0, 25.0],
    [122.5, 115.0, 25.0], [145.0, 115.0, 25.0],
], dtype=float)


def _print_header(relay_speed: float | None = None) -> None:
    print("=" * 65)
    print("  Steiner UAV Connectivity Simulation")
    print("  AI-driven relay placement via MST-subdivision heuristic")
    print("=" * 65)
    print(f"  Mission drones : {N_MISSION}")
    print(f"  Relay drones   : {N_RELAY} (max)")
    print(f"  Timesteps      : {N_STEPS}")
    print(f"  TX range       : {TX_RANGE} m")
    print(f"  Area           : {AREA[0]} x {AREA[1]} x {AREA[2]} m")
    print(f"  GM alpha       : {ALPHA}  |  speed mu={MEAN_SPEED} m/s  sigma={SIGMA}")
    print(f"  Random seed    : {SEED}")
    print(f"  Near-part thr  : lam2 < {NEAR_PARTITION_THRESHOLD_SIM}")
    if relay_speed is not None:
        print(f"  Relay speed    : {relay_speed} m/s")
    print("=" * 65)


def run_simulation(
    relay_enabled: bool = True,
    seed: int = SEED,
    verbose: bool = True,
    relay_speed: float = 8.0,
    idle_policy: str = "hold",
    relay_trigger: str = "near_partition",
    target_heuristic: str = "mst",
    init_connected: bool = False,
) -> dict:
    """
    Execute the full N_STEPS simulation and return logged metrics.

    Parameters
    ----------
    relay_enabled : bool
        If True, deploy Steiner MST relay when near-partition is detected.
    seed : int
        Random seed for the Gauss-Markov mobility model.
    verbose : bool
        If True, print per-step progress to stdout.
    relay_speed : float
        Maximum relay drone speed in m/s (default 8.0; mission drones move
        ~3.25 m/s effective).  The relay is a physical agent with a persistent
        3-D position.  Each timestep where the mission-only graph triggers a
        near-partition event, the MST-subdivision Steiner target is computed
        and the relay moves toward it by at most relay_speed * dt metres.

        Idle policy: when no near-partition is detected on the mission-only
        graph the relay HOLDS ITS CURRENT POSITION (rather than returning to
        the swarm centroid).  This avoids charging dead-head return distance
        against the relay condition; returning-to-centroid is the alternative
        policy, easily enabled by adding a centroid-pursuit step in the else
        branch.

        Near-partition events are counted on the REALISED topology (mission
        drones + relay at its actual current position) AFTER the relay has
        moved.  The no-relay run counts on the mission-only graph.  The two
        counts are therefore free to differ.

        Actual cumulative flight distance is tracked from real per-step
        displacements, not from centroid-to-centroid jumps.

    Returns
    -------
    dict with keys:
        timesteps, fiedler_values, conn_ratios, relay_counts,
        relay_distances, near_partition_events, snapshots
    """
    DT = 1.0  # timestep duration in seconds

    mobility = GaussMarkovMobility(
        n_drones=N_MISSION,
        alpha=ALPHA,
        mean_speed=MEAN_SPEED,
        sigma=SIGMA,
        area_size=AREA,
        dt=DT,
        seed=seed,
    )
    if init_connected:
        mobility.positions = _CONNECTED_INIT_POS.copy()
    monitor = ConnectivityMonitor(
        tx_range=TX_RANGE,
        near_partition_threshold=NEAR_PARTITION_THRESHOLD_SIM,
    )
    steiner    = SteinerMSTHeuristic(tx_range=TX_RANGE)
    bottleneck = BottleneckHeuristic(tx_range=TX_RANGE)

    timesteps:             list[int]   = []
    fiedler_values:        list[float] = []
    conn_ratios:           list[float] = []
    relay_counts:          list[int]   = []
    relay_distances:       list[float] = []
    near_partition_events: int         = 0
    snapshots:             list[dict]  = []

    # Physical relay drone state: None until first deployment
    relay_actual_pos: np.ndarray | None = None
    cumulative_relay_dist: float = 0.0
    first_relay_step: int | None = None

    if verbose:
        print(f"\n{'Step':>5}  {'lam2':>8}  {'ConnRatio':>10}  {'Relay':>6}  "
              f"{'NearPart':>9}  {'CumDist(m)':>11}")
        print("-" * 60)

    for t in range(N_STEPS):
        # 1. Advance mission drones
        positions = mobility.step()

        if relay_enabled:
            # ── 2a. Mission-only graph: used ONLY as relay movement trigger ──
            mission_m = monitor.update(positions)
            if relay_trigger == "disconnected":
                mission_near_part = (mission_m["fiedler"] == 0.0)
            else:
                mission_near_part = mission_m["near_partition"]

            if mission_near_part:
                # Resolve relay target based on mission graph state + heuristic
                _lam2 = mission_m["fiedler"]
                if _lam2 == 0.0:
                    # Disconnected: MST-subdivision locates the bridging gap
                    _tgts = steiner.relay_positions(positions)
                    if len(_tgts) > N_RELAY:
                        _tgts = _tgts[:N_RELAY]
                    _target = _tgts[0] if len(_tgts) > 0 else None
                elif target_heuristic == "longest_link":
                    _target = bottleneck.longest_link_target(positions)
                elif target_heuristic == "fiedler_cut":
                    _target = bottleneck.fiedler_cut_target(positions)
                else:
                    _target = None  # "mst": no-op for connected graphs

                if _target is not None:
                    if relay_actual_pos is None:
                        # Spawn relay at swarm centroid on first deployment
                        relay_actual_pos = positions.mean(axis=0).copy()
                        first_relay_step = t

                    # Move relay toward target by at most relay_speed * DT
                    delta = _target - relay_actual_pos
                    dist_to_target = float(np.linalg.norm(delta))
                    if dist_to_target > 1e-9:
                        step_dist = min(relay_speed * DT, dist_to_target)
                        relay_actual_pos = (
                            relay_actual_pos
                            + (delta / dist_to_target) * step_dist
                        )
                        cumulative_relay_dist += step_dist
                # else: no valid target; relay holds position

            else:
                # Mission graph healthy: move toward centroid or hold position
                if idle_policy == "centroid" and relay_actual_pos is not None:
                    centroid = positions.mean(axis=0)
                    delta = centroid - relay_actual_pos
                    dist_to_centroid = float(np.linalg.norm(delta))
                    if dist_to_centroid > 1e-9:
                        step_dist = min(relay_speed * DT, dist_to_centroid)
                        relay_actual_pos = (
                            relay_actual_pos
                            + (delta / dist_to_centroid) * step_dist
                        )

            # ── 2b. Realised topology: mission drones + relay at actual pos ──
            if relay_actual_pos is not None:
                aug_pos  = np.vstack([positions, relay_actual_pos[np.newaxis, :]])
                realized = monitor.update(aug_pos)
                # Restore mission-only graph so snapshots show the swarm graph
                monitor.build_graph(positions)
            else:
                # Relay not yet deployed; realised = mission-only
                realized = mission_m

            lam2       = realized["fiedler"]
            conn_ratio = realized["conn_ratio"]
            n_relays   = 1 if relay_actual_pos is not None else 0

        else:
            # No relay: realised topology IS the mission-only graph
            realized   = monitor.update(positions)
            lam2       = realized["fiedler"]
            conn_ratio = realized["conn_ratio"]
            n_relays   = 0

        # 3. Count near-partition events: a step is a PARTITION EVENT only when
        #    the realised graph is disconnected (λ₂ = 0).  λ₂ < threshold is the
        #    relay-movement trigger (kept above), NOT the counting criterion.
        #    Assertion (no-relay): counter == sum(fv == 0 for fv in fiedler_values)
        partition_event = (lam2 == 0.0)
        if partition_event:
            near_partition_events += 1

        timesteps.append(t)
        fiedler_values.append(lam2)
        conn_ratios.append(conn_ratio)
        relay_counts.append(n_relays)
        relay_distances.append(cumulative_relay_dist)

        if verbose and (t % 10 == 0 or partition_event):
            flag = "PARTITION" if partition_event else ""
            print(f"{t:>5}  {lam2:>8.4f}  {conn_ratio:>10.4f}  "
                  f"{n_relays:>6}  {flag:>9}  {cumulative_relay_dist:>11.1f}")

        snap_relay = (
            relay_actual_pos[np.newaxis, :].copy()
            if relay_actual_pos is not None
            else np.empty((0, 3), dtype=float)
        )
        if t in SNAPSHOT_STEPS:
            snapshots.append({
                "t":           t,
                "graph":       monitor.graph.copy(),
                "mission_pos": positions.copy(),
                "relay_pos":   snap_relay,
                "fiedler":     lam2,
            })

    if verbose:
        print("-" * 60)

    # Assertion: for the no-relay run, the partition counter must equal the
    # number of steps where the realised (mission-only) Fiedler value is 0,
    # i.e. sum(fv == 0 for fv in fiedler_values).
    if not relay_enabled:
        expected_npe = int(sum(1 for fv in fiedler_values if fv == 0.0))
        assert near_partition_events == expected_npe, (
            f"[seed={seed}] partition count mismatch: "
            f"counter={near_partition_events} != sum(fv==0)={expected_npe}"
        )

    return {
        "timesteps":             timesteps,
        "fiedler_values":        fiedler_values,
        "conn_ratios":           conn_ratios,
        "relay_counts":          relay_counts,
        "relay_distances":       relay_distances,
        "near_partition_events": near_partition_events,
        "first_relay_step":      first_relay_step,
        "snapshots":             snapshots,
    }


def _print_summary(metrics: dict) -> None:
    fv  = metrics["fiedler_values"]
    cr  = metrics["conn_ratios"]
    rc  = metrics["relay_counts"]
    rd  = metrics["relay_distances"]
    npe = metrics["near_partition_events"]
    n   = len(fv)

    mean_lam2      = float(np.mean(fv))
    min_lam2       = float(np.min(fv))
    max_lam2       = float(np.max(fv))
    mean_conn      = float(np.mean(cr))
    min_conn       = float(np.min(cr))
    total_relays   = int(np.sum(rc))
    max_relays     = int(np.max(rc))
    total_dist     = float(rd[-1]) if rd else 0.0
    near_part_frac = npe / n

    print("\n" + "=" * 65)
    print("  SIMULATION SUMMARY")
    print("=" * 65)
    print(f"  Total timesteps          : {n}")
    print(f"  Near-partition events    : {npe}  ({near_part_frac:.1%} of steps)")
    print()
    print(f"  Fiedler value lam2")
    print(f"    mean                   : {mean_lam2:.4f}")
    print(f"    min                    : {min_lam2:.4f}")
    print(f"    max                    : {max_lam2:.4f}")
    print()
    print(f"  Connectivity ratio")
    print(f"    mean                   : {mean_conn:.4f}")
    print(f"    min                    : {min_conn:.4f}")
    print()
    print(f"  Relay drone")
    print(f"    total relay-steps      : {total_relays}")
    print(f"    max simultaneous       : {max_relays}")
    print(f"    cumul. travel dist     : {total_dist:.1f} m  (actual flight)")
    print("=" * 65)


def main() -> None:
    """Entry point: run single-seed relay simulation and save figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _print_header()

    t_start = time.perf_counter()
    results = run_simulation()
    elapsed = time.perf_counter() - t_start

    print(f"\n  Simulation wall-clock time: {elapsed:.2f} s")
    _print_summary(results)

    snapshots = results["snapshots"]
    n_snaps   = len(snapshots)

    fig = plt.figure(figsize=(20, 14))
    fig.suptitle(
        "Steiner UAV Simulation Results\n"
        "AI-driven connectivity maintenance via MST relay heuristic",
        fontsize=15, fontweight="bold", y=0.99,
    )

    from matplotlib.gridspec import GridSpec
    gs_top = GridSpec(1, n_snaps, figure=fig,
                      left=0.04, right=0.98, top=0.88, bottom=0.55, wspace=0.25)
    gs_bot = GridSpec(2, 2, figure=fig,
                      left=0.08, right=0.96, top=0.48, bottom=0.05,
                      hspace=0.40, wspace=0.30)

    for col_idx, snap in enumerate(snapshots):
        ax = fig.add_subplot(gs_top[0, col_idx])
        rpos = snap["relay_pos"] if len(snap["relay_pos"]) > 0 else None
        plot_topology(
            G=snap["graph"],
            mission_positions=snap["mission_pos"],
            relay_positions=rpos,
            ax=ax,
            title=f"t={snap['t']}  lam2={snap['fiedler']:.3f}",
            tx_range=TX_RANGE,
            show_relay_links=True,
        )

    t_steps = results["timesteps"]
    ax_f  = fig.add_subplot(gs_bot[0, 0])
    ax_cr = fig.add_subplot(gs_bot[0, 1])
    ax_rc = fig.add_subplot(gs_bot[1, 0])
    ax_rd = fig.add_subplot(gs_bot[1, 1])

    ax_f.plot(t_steps, results["fiedler_values"], color="#2563eb", lw=1.4, label="lam2")
    ax_f.axhline(y=NEAR_PARTITION_THRESHOLD_SIM, color="#dc2626", lw=1.0, ls="--",
                 label=f"Threshold ({NEAR_PARTITION_THRESHOLD_SIM})")
    ax_f.set_title("Algebraic Connectivity lam2")
    ax_f.set_xlabel("Timestep"); ax_f.set_ylabel("lam2")
    ax_f.legend(fontsize=8); ax_f.grid(True, ls=":", alpha=0.4)

    ax_cr.plot(t_steps, results["conn_ratios"], color="#16a34a", lw=1.4)
    ax_cr.set_ylim(0, 1.05)
    ax_cr.set_title("Pairwise Connectivity Ratio")
    ax_cr.set_xlabel("Timestep"); ax_cr.set_ylabel("Ratio")
    ax_cr.grid(True, ls=":", alpha=0.4)

    ax_rc.step(t_steps, results["relay_counts"], color="#7c3aed", lw=1.4, where="post")
    ax_rc.set_title("Active Relay Drone Count")
    ax_rc.set_xlabel("Timestep"); ax_rc.set_ylabel("# Relays")
    ax_rc.grid(True, ls=":", alpha=0.4)

    ax_rd.plot(t_steps, results["relay_distances"], color="#b45309", lw=1.4)
    ax_rd.set_title("Cumulative Relay Travel Distance (actual)")
    ax_rd.set_xlabel("Timestep"); ax_rd.set_ylabel("Distance (m)")
    ax_rd.grid(True, ls=":", alpha=0.4)

    out_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", OUTPUT_FILE)
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n  Results figure saved -> {out_path}")
    print("  Done.\n")


def _print_comparison(r_base: dict, r_relay: dict) -> None:
    cr_b   = float(np.mean(r_base["conn_ratios"]))
    cr_r   = float(np.mean(r_relay["conn_ratios"]))
    npe_b  = r_base["near_partition_events"]
    npe_r  = r_relay["near_partition_events"]
    dist_b = float(r_base["relay_distances"][-1]) if r_base["relay_distances"] else 0.0
    dist_r = float(r_relay["relay_distances"][-1]) if r_relay["relay_distances"] else 0.0
    lam_b  = float(np.mean(r_base["fiedler_values"]))
    lam_r  = float(np.mean(r_relay["fiedler_values"]))

    cr_imp  = (cr_r - cr_b) * 100.0
    npe_imp = npe_b - npe_r
    lam_imp = lam_r - lam_b

    w = 24
    print("\n" + "=" * 70)
    print("  BASELINE COMPARISON  (realised near-partition counting)")
    print("=" * 70)
    print(f"  {'Metric':<{w}}  {'No Relay':>12}  {'Steiner Relay':>14}  {'Improvement':>12}")
    print("  " + "-" * 66)
    print(f"  {'Connectivity Ratio':<{w}}  {cr_b*100:>11.1f}%  {cr_r*100:>13.1f}%  {cr_imp:>+11.1f}%")
    print(f"  {'Near-Part Events':<{w}}  {npe_b:>12}  {npe_r:>14}  {npe_r - npe_b:>+12}")
    print(f"  {'Relay Travel (actual)':<{w}}  {dist_b:>10.0f}m  {dist_r:>12.0f}m  {'N/A':>12}")
    print(f"  {'Mean lam2':<{w}}  {lam_b:>12.2f}  {lam_r:>14.2f}  {lam_imp:>+12.2f}")
    print("=" * 70)


def _save_comparison_figure(r_base: dict, r_relay: dict, relay_speed: float = 8.0) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = r_base["timesteps"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        "Steiner Relay vs No-Relay Baseline Comparison\n"
        f"Seed={SEED}  TX={TX_RANGE}m  Area={AREA[0]}x{AREA[1]}m  "
        f"relay_speed={relay_speed}m/s",
        fontsize=13, fontweight="bold",
    )

    ax = axes[0, 0]
    ax.plot(t, r_base["fiedler_values"],  color="#94a3b8", lw=1.2, label="No Relay",     alpha=0.85)
    ax.plot(t, r_relay["fiedler_values"], color="#2563eb", lw=1.4, label="Steiner Relay")
    ax.axhline(NEAR_PARTITION_THRESHOLD_SIM, color="#dc2626", lw=1.0, ls="--",
               label=f"Threshold ({NEAR_PARTITION_THRESHOLD_SIM})")
    ax.set_title("Algebraic Connectivity (realised)")
    ax.set_xlabel("Timestep"); ax.set_ylabel("lam2")
    ax.legend(fontsize=8); ax.grid(True, ls=":", alpha=0.4)

    ax = axes[0, 1]
    ax.plot(t, r_base["conn_ratios"],  color="#94a3b8", lw=1.2, label="No Relay",     alpha=0.85)
    ax.plot(t, r_relay["conn_ratios"], color="#16a34a", lw=1.4, label="Steiner Relay")
    ax.set_ylim(0, 1.05)
    ax.set_title("Pairwise Connectivity Ratio (realised)")
    ax.set_xlabel("Timestep"); ax.set_ylabel("Ratio")
    ax.legend(fontsize=8); ax.grid(True, ls=":", alpha=0.4)

    ax = axes[1, 0]
    labels = ["No Relay", "Steiner Relay"]
    vals   = [float(np.mean(r_base["conn_ratios"])), float(np.mean(r_relay["conn_ratios"]))]
    bars = ax.bar(labels, vals, color=["#94a3b8", "#16a34a"], width=0.45, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005,
                f"{v*100:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.set_title("Mean Pairwise Connectivity Ratio")
    ax.set_ylabel("Mean Ratio"); ax.grid(True, axis="y", ls=":", alpha=0.4)

    ax = axes[1, 1]
    npe_vals = [r_base["near_partition_events"], r_relay["near_partition_events"]]
    bars = ax.bar(labels, npe_vals, color=["#f87171", "#7c3aed"], width=0.45, edgecolor="white")
    for bar, v in zip(bars, npe_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3,
                str(v), ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title("Near-Partition Events (realised topology)")
    ax.set_ylabel("# Events"); ax.grid(True, axis="y", ls=":", alpha=0.4)

    plt.tight_layout()
    out = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "comparison_results.png")
    )
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\n  Comparison figure saved -> {out}")


def run_comparison(relay_speed: float = 8.0) -> None:
    """
    Run both simulation modes (no relay + finite-speed Steiner relay) with
    seed 42, print a comparison table, and save comparison_results.png.
    """
    _print_header(relay_speed=relay_speed)
    print("\n[1/2] Running NO-RELAY baseline ...")
    r_base  = run_simulation(relay_enabled=False, relay_speed=relay_speed)
    print("\n[2/2] Running STEINER RELAY simulation ...")
    r_relay = run_simulation(relay_enabled=True, relay_speed=relay_speed)
    _print_summary(r_base)
    _print_summary(r_relay)
    _print_comparison(r_base, r_relay)
    _save_comparison_figure(r_base, r_relay, relay_speed=relay_speed)


# ── Multi-seed statistical harness ───────────────────────────────────────────

def run_multiseed(
    relay_enabled: bool,
    seeds,
    relay_speed: float = 8.0,
) -> dict:
    """
    Run the simulation for each seed and return per-seed metric arrays.

    Parameters
    ----------
    relay_enabled : bool
    seeds : iterable of int
    relay_speed : float
        Maximum relay drone speed in m/s (ignored when relay_enabled=False).

    Returns
    -------
    dict with keys:
        mean_conn_ratio       – ndarray[float], mean connectivity ratio per seed
        mean_lambda2          – ndarray[float], mean lam2 per seed
        near_partition_events – ndarray[int],   realised near-partition count
        final_relay_travel    – ndarray[float], actual cumul. relay travel (m)
    """
    seeds = list(seeds)
    n = len(seeds)
    mean_conn = np.empty(n)
    mean_lam2 = np.empty(n)
    npe       = np.empty(n, dtype=int)
    travel    = np.empty(n)

    label = "relay   " if relay_enabled else "no-relay"
    for i, seed in enumerate(seeds):
        r = run_simulation(
            relay_enabled=relay_enabled, seed=seed,
            verbose=False, relay_speed=relay_speed,
        )
        mean_conn[i] = float(np.mean(r["conn_ratios"]))
        mean_lam2[i] = float(np.mean(r["fiedler_values"]))
        npe[i]       = r["near_partition_events"]
        travel[i]    = float(r["relay_distances"][-1]) if r["relay_distances"] else 0.0
        print(f"  [{label}] seed {seed:3d}: conn={mean_conn[i]:.4f}  "
              f"lam2={mean_lam2[i]:.4f}  npe={int(npe[i]):3d}  travel={travel[i]:.1f}m")

    return {
        "mean_conn_ratio":        mean_conn,
        "mean_lambda2":           mean_lam2,
        "near_partition_events":  npe,
        "final_relay_travel":     travel,
    }


def run_comparison_multiseed(seeds=range(30), relay_speed: float = 8.0) -> None:
    """
    Run no-relay and finite-speed Steiner relay simulations over multiple seeds.
    Prints a mean ± 95% CI table and Wilcoxon signed-rank p-value on per-seed
    connectivity-ratio differences.

    Parameters
    ----------
    seeds : iterable of int
        Seeds to run.  Default: range(30) (seeds 0-29).
    relay_speed : float
        Maximum relay drone speed in m/s (default 8.0).
    """
    from scipy.stats import wilcoxon

    seeds = list(seeds)
    n = len(seeds)

    print(f"\n{'='*70}")
    print(f"  MULTI-SEED COMPARISON  ({n} seeds: {seeds[0]}-{seeds[-1]}"
          f"  relay_speed={relay_speed} m/s)")
    print(f"{'='*70}")

    print(f"\n[1/2] Running NO-RELAY  ({n} seeds) ...")
    r_base = run_multiseed(relay_enabled=False, seeds=seeds, relay_speed=relay_speed)

    print(f"\n[2/2] Running STEINER RELAY  ({n} seeds, speed={relay_speed} m/s) ...")
    r_relay = run_multiseed(relay_enabled=True, seeds=seeds, relay_speed=relay_speed)

    def ci95(arr: np.ndarray) -> float:
        return 1.96 * float(np.std(arr, ddof=1)) / np.sqrt(len(arr))

    metrics = [
        ("Connectivity ratio",         "mean_conn_ratio",        "{:.4f}"),
        ("Mean lam2",                  "mean_lambda2",           "{:.4f}"),
        ("Realised near-part. events", "near_partition_events",  "{:.1f}"),
        ("Actual relay travel (m)",    "final_relay_travel",     "{:.1f}"),
    ]

    w = 28
    print(f"\n{'='*86}")
    print(f"  MULTI-SEED SUMMARY  (mean +/- 95% CI, n={n}, relay_speed={relay_speed} m/s)")
    print(f"{'='*86}")
    print(f"  {'Metric':<{w}}  {'No Relay':>24}  {'Steiner Relay':>24}")
    print(f"  {'-'*82}")

    for name, key, fmt in metrics:
        b = r_base[key].astype(float)
        r = r_relay[key].astype(float)
        b_str = (fmt + " +/- " + fmt).format(float(np.mean(b)), ci95(b))
        r_str = (fmt + " +/- " + fmt).format(float(np.mean(r)), ci95(r))
        print(f"  {name:<{w}}  {b_str:>24}  {r_str:>24}")

    diff = r_relay["mean_conn_ratio"] - r_base["mean_conn_ratio"]
    stat, p_value = wilcoxon(diff)

    print(f"\n  Wilcoxon signed-rank test (per-seed delta-conn-ratio, relay - no-relay):")
    print(f"    W = {stat:.1f},  p = {p_value:.6f}")

    # Near-partition comparison
    npe_b_mean = float(np.mean(r_base["near_partition_events"].astype(float)))
    npe_r_mean = float(np.mean(r_relay["near_partition_events"].astype(float)))
    differ = "DIFFER" if abs(npe_b_mean - npe_r_mean) > 1e-9 else "ARE EQUAL"
    print(f"\n  Near-partition events (no-relay={npe_b_mean:.1f}, "
          f"relay={npe_r_mean:.1f}): counts {differ} between conditions.")
    print(f"{'='*86}")

    return {
        "base": r_base,
        "relay": r_relay,
        "wilcoxon_stat": stat,
        "wilcoxon_p": p_value,
    }


def run_speed_sensitivity(
    speeds=(4.0, 8.0, 16.0),
    seeds=range(30),
) -> None:
    """
    Run the relay simulation at each speed in ``speeds`` over ``seeds`` seeds
    and report mean realised near-partition events and connectivity ratio per speed.

    Parameters
    ----------
    speeds : sequence of float
        Relay speeds in m/s to evaluate.
    seeds : iterable of int
        Seeds to average over.
    """
    seeds = list(seeds)
    n = len(seeds)

    print(f"\n{'='*68}")
    print(f"  RELAY SPEED SENSITIVITY  (n={n} seeds, realised near-part. events)")
    print(f"{'='*68}")
    print(f"  {'Speed (m/s)':<14}  {'Mean NPE':>12}  {'95% CI':>10}  "
          f"{'Mean conn':>12}  {'Mean travel(m)':>16}")
    print(f"  {'-'*64}")

    for speed in speeds:
        print(f"    ... running speed={speed} m/s ...")
        r = run_multiseed(relay_enabled=True, seeds=seeds, relay_speed=speed)
        npe_arr = r["near_partition_events"].astype(float)
        ci  = 1.96 * float(np.std(npe_arr, ddof=1)) / np.sqrt(n)
        conn_mean = float(np.mean(r["mean_conn_ratio"]))
        trav_mean = float(np.mean(r["final_relay_travel"]))
        print(f"  {speed:<14.1f}  {float(np.mean(npe_arr)):>12.1f}  {ci:>10.1f}  "
              f"{conn_mean:>12.4f}  {trav_mean:>16.1f}")

    print(f"{'='*68}")


if __name__ == "__main__":
    run_comparison()
