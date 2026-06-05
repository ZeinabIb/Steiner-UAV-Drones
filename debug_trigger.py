"""
debug_trigger.py
================
Confirms WHY truly-reactive (λ₂=0) and threshold-anticipatory (λ₂<0.5)
produce bit-identical results.

Hypothesis: steiner.relay_positions() returns EMPTY whenever the mission
graph is connected (λ₂ > 0), because a connected proximity graph cannot
have an MST edge longer than tx_range (proved below). Therefore the relay
never moves on near-partition-but-still-connected steps, and both triggers
degrade to the same "move only when λ₂=0" behaviour.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from steiner_uav.graph.connectivity import ConnectivityMonitor, NEAR_PARTITION_THRESHOLD
from steiner_uav.steiner.mst_heuristic import SteinerMSTHeuristic
from steiner_uav.mobility.gauss_markov import GaussMarkovMobility
from steiner_uav.simulation.run_sim import (
    N_MISSION, N_STEPS, TX_RANGE, AREA, ALPHA, MEAN_SPEED, SIGMA,
    NEAR_PARTITION_THRESHOLD_SIM, run_simulation,
)

# ── 1. Runtime trigger values ─────────────────────────────────────────────────

print("=" * 68)
print("  STEP 1: RUNTIME PREDICATE VALUES")
print("=" * 68)

monitor_test = ConnectivityMonitor(
    tx_range=TX_RANGE,
    near_partition_threshold=NEAR_PARTITION_THRESHOLD_SIM,
)
print(f"\n  ConnectivityMonitor.threshold   = {monitor_test.threshold!r}  (id={id(monitor_test.threshold)})")
print(f"  NEAR_PARTITION_THRESHOLD_SIM    = {NEAR_PARTITION_THRESHOLD_SIM!r}  (id={id(NEAR_PARTITION_THRESHOLD_SIM)})")
print(f"  NEAR_PARTITION_THRESHOLD        = {NEAR_PARTITION_THRESHOLD!r}  (id={id(NEAR_PARTITION_THRESHOLD)})")
print()
print("  For relay_trigger='disconnected': predicate = (mission_m['fiedler'] == 0.0)")
print("  For relay_trigger='near_partition': predicate = mission_m['near_partition']")
print(f"                                               = (fiedler_value < {monitor_test.threshold})")
print()
print("  These ARE different objects and values.  The predicates differ when λ₂ ∈ (0, 0.5).")
print("  Searching for why they produce identical relay behaviour ...")


# ── 2. Steiner heuristic returns empty on connected steps ─────────────────────

print("\n" + "=" * 68)
print("  STEP 2: STEINER HEURISTIC OUTPUT ON CONNECTED vs DISCONNECTED STEPS")
print("=" * 68)

steiner = SteinerMSTHeuristic(tx_range=TX_RANGE)
monitor = ConnectivityMonitor(tx_range=TX_RANGE, near_partition_threshold=NEAR_PARTITION_THRESHOLD_SIM)

connected_steps_with_relays    = 0
connected_steps_without_relays = 0
disconnected_steps_with_relays    = 0
disconnected_steps_without_relays = 0

# Run seed 0 and check steiner output at every step
mobility = GaussMarkovMobility(
    n_drones=N_MISSION, alpha=ALPHA, mean_speed=MEAN_SPEED,
    sigma=SIGMA, area_size=AREA, dt=1.0, seed=0,
)
for t in range(N_STEPS):
    positions = mobility.step()
    m = monitor.update(positions)
    lam2 = m["fiedler"]
    is_connected = (lam2 > 0.0)
    targets = steiner.relay_positions(positions)
    n_targets = len(targets)

    if is_connected:
        if n_targets > 0:
            connected_steps_with_relays += 1
        else:
            connected_steps_without_relays += 1
    else:
        if n_targets > 0:
            disconnected_steps_with_relays += 1
        else:
            disconnected_steps_without_relays += 1

print(f"\n  Seed 0 over {N_STEPS} steps:")
print(f"  Connected (λ₂>0):     steiner returns NON-EMPTY: {connected_steps_with_relays}")
print(f"  Connected (λ₂>0):     steiner returns EMPTY    : {connected_steps_without_relays}")
print(f"  Disconnected (λ₂=0):  steiner returns NON-EMPTY: {disconnected_steps_with_relays}")
print(f"  Disconnected (λ₂=0):  steiner returns EMPTY    : {disconnected_steps_without_relays}")

print()
if connected_steps_with_relays == 0:
    print("  CONFIRMED: steiner.relay_positions() returns EMPTY on every connected step.")
    print("  The relay never moves during near-partition-but-connected warnings.")
    print()
    print("  PROOF SKETCH: For connected proximity graph G (all edges ≤ tx_range),")
    print("  running Kruskal on the complete Euclidean-distance graph processes")
    print("  all edges ≤ tx_range first; those alone span every component of G")
    print("  (since G is connected), so no edge > tx_range is ever needed.")
    print("  MST has no edge > tx_range → zero relay candidates → empty return.")
else:
    print(f"  UNEXPECTED: {connected_steps_with_relays} connected steps returned non-empty steiner output.")


# ── 3. Near-partition but connected: how many steps? ─────────────────────────

print("\n" + "=" * 68)
print("  STEP 3: NEAR-PARTITION (0 < λ₂ < 0.5) STEP COUNT ACROSS 30 SEEDS")
print("=" * 68)
print(f"\n  Near-partition threshold = {NEAR_PARTITION_THRESHOLD_SIM}")
print(f"  {'Seed':>4}  {'Steps λ₂=0':>12}  {'Steps 0<λ₂<0.5':>16}  {'Wasted triggers':>18}")
print(f"  {'-'*56}")

total_disconnected = 0
total_near_but_connected = 0
for seed in range(30):
    mob = GaussMarkovMobility(
        n_drones=N_MISSION, alpha=ALPHA, mean_speed=MEAN_SPEED,
        sigma=SIGMA, area_size=AREA, dt=1.0, seed=seed,
    )
    mon = ConnectivityMonitor(tx_range=TX_RANGE,
                              near_partition_threshold=NEAR_PARTITION_THRESHOLD_SIM)
    disc = near_conn = 0
    for _ in range(N_STEPS):
        pos = mob.step()
        m = mon.update(pos)
        lam2 = m["fiedler"]
        if lam2 == 0.0:
            disc += 1
        elif lam2 < NEAR_PARTITION_THRESHOLD_SIM:
            near_conn += 1
    total_disconnected += disc
    total_near_but_connected += near_conn
    print(f"  {seed:>4}  {disc:>12}  {near_conn:>16}  {near_conn:>18} (relay triggered but no-op)")

print(f"  {'-'*56}")
print(f"  {'TOTAL':>4}  {total_disconnected:>12}  {total_near_but_connected:>16}  "
      f"{total_near_but_connected:>18}")
print(f"\n  Mean per seed:  disconnected={total_disconnected/30:.1f}  "
      f"near-but-connected={total_near_but_connected/30:.1f}")


# ── 4. Seed 1: first relay activation under each trigger ─────────────────────

print("\n" + "=" * 68)
print("  STEP 4: SEED 1 — FIRST 5 RELAY ACTIVATION STEPS, EACH TRIGGER")
print("=" * 68)

for trigger_name, trigger_val in [("near_partition (λ₂<0.5)", "near_partition"),
                                   ("disconnected  (λ₂=0)  ", "disconnected")]:
    mob = GaussMarkovMobility(
        n_drones=N_MISSION, alpha=ALPHA, mean_speed=MEAN_SPEED,
        sigma=SIGMA, area_size=AREA, dt=1.0, seed=1,
    )
    mon  = ConnectivityMonitor(tx_range=TX_RANGE, near_partition_threshold=NEAR_PARTITION_THRESHOLD_SIM)
    ste  = SteinerMSTHeuristic(tx_range=TX_RANGE)
    relay_actual_pos = None
    activations = []

    for t in range(N_STEPS):
        positions = mob.step()
        m = mon.update(positions)
        lam2 = m["fiedler"]

        if trigger_val == "disconnected":
            fires = (lam2 == 0.0)
        else:
            fires = m["near_partition"]

        if fires:
            targets = ste.relay_positions(positions)
            n_tgt = len(targets)
            if n_tgt > 0:
                if relay_actual_pos is None:
                    relay_actual_pos = positions.mean(axis=0).copy()
                if len(activations) < 5:
                    activations.append((t, lam2, n_tgt, "MOVES"))
            else:
                if len(activations) < 5:
                    activations.append((t, lam2, n_tgt, "fires-but-no-op"))

    print(f"\n  Trigger: {trigger_name}")
    print(f"  {'Step':>6}  {'λ₂':>8}  {'Steiner targets':>16}  {'Action':>20}")
    print(f"  {'-'*54}")
    for (t, lam2, n_tgt, action) in activations:
        print(f"  {t:>6}  {lam2:>8.4f}  {n_tgt:>16}  {action:>20}")


# ── 5. Assertion ──────────────────────────────────────────────────────────────

print("\n" + "=" * 68)
print("  STEP 5: ASSERTION — first MOVEMENT step must differ between triggers")
print("=" * 68)

def first_movement_step(seed, trigger_val):
    """Return (step, lam2) of first timestep relay actually moves (not just fires)."""
    mob = GaussMarkovMobility(
        n_drones=N_MISSION, alpha=ALPHA, mean_speed=MEAN_SPEED,
        sigma=SIGMA, area_size=AREA, dt=1.0, seed=seed,
    )
    mon = ConnectivityMonitor(tx_range=TX_RANGE, near_partition_threshold=NEAR_PARTITION_THRESHOLD_SIM)
    ste = SteinerMSTHeuristic(tx_range=TX_RANGE)
    for t in range(N_STEPS):
        pos = mob.step()
        m = mon.update(pos)
        lam2 = m["fiedler"]
        fires = (lam2 == 0.0) if trigger_val == "disconnected" else m["near_partition"]
        if fires:
            tgts = ste.relay_positions(pos)
            if len(tgts) > 0:
                return (t, lam2)
    return (None, None)

print()
different_found = False
for seed in range(30):
    t_disc, lam2_disc = first_movement_step(seed, "disconnected")
    t_near, lam2_near = first_movement_step(seed, "near_partition")
    if t_disc != t_near:
        different_found = True
        print(f"  seed {seed:2d}: disconnected first moves at t={t_disc} (λ₂={lam2_disc:.4f}), "
              f"near_partition at t={t_near} (λ₂={lam2_near:.4f})")

if not different_found:
    print("  ASSERTION FAILED: first relay movement step is IDENTICAL for all 30 seeds")
    print("  under both triggers. The Steiner heuristic only produces targets when")
    print("  λ₂ = 0 (disconnected), making both trigger conditions behaviourally")
    print("  identical. The near-partition threshold has NO effect on relay dispatch.")
else:
    print("  Assertion passed: at least one seed differs (unexpected).")

print()
