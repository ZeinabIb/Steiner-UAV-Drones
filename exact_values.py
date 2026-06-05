"""
exact_values.py
===============
Compute every requested exact value for connected-init, N=10, 30 seeds.
All numbers printed with full precision; sources cited inline.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from scipy.stats import wilcoxon

from steiner_uav.simulation.run_sim import run_simulation   # steiner_uav/simulation/run_sim.py

SEEDS      = list(range(30))
RELAY_SPEED = 8.0

COND = [
    ("A", dict(relay_enabled=False)),
    ("B", dict(relay_enabled=True, relay_trigger="disconnected",
               target_heuristic="mst")),
    ("C", dict(relay_enabled=True, relay_trigger="near_partition",
               target_heuristic="longest_link")),
    ("D", dict(relay_enabled=True, relay_trigger="near_partition",
               target_heuristic="fiedler_cut")),
]

# ── helpers ───────────────────────────────────────────────────────────────────

def episodes(fv):
    """maximal contiguous runs of lam2==0"""
    n, in_ep = 0, False
    for v in fv:
        if v == 0.0:
            if not in_ep: n += 1; in_ep = True
        else: in_ep = False
    return n

def first_onset(fv):
    for t, v in enumerate(fv):
        if v == 0.0: return t
    return None

def ci(arr):
    a = np.asarray(arr, float)
    return 1.96 * a.std(ddof=1) / np.sqrt(len(a))


# ── run ───────────────────────────────────────────────────────────────────────

print("Running 4 × 30 (connected init) ...")
R = {}
for tag, kw in COND:
    R[tag] = {}
    for s in SEEDS:
        # source: run_simulation() in steiner_uav/simulation/run_sim.py
        R[tag][s] = run_simulation(seed=s, verbose=False,
                                   relay_speed=RELAY_SPEED,
                                   init_connected=True, **kw)
    print(f"  [{tag}] done")

# ── per-seed arrays ───────────────────────────────────────────────────────────
# episodes:  from fiedler_values  (run_sim.py → fiedler_values list)
# duration:  near_partition_events (run_sim.py → near_partition_events counter,
#            == sum(fv==0); asserted in run_simulation for no-relay)
# cr:        mean of conn_ratios (run_sim.py → ConnectivityMonitor.connectivity_ratio,
#            graph/connectivity.py:ConnectivityMonitor.connectivity_ratio)
# travel:    relay_distances[-1] (run_sim.py → relay_distances list)
# frs:       first_relay_step (run_sim.py → first_relay_step variable)

ep  = {t: np.array([episodes(R[t][s]["fiedler_values"])          for s in SEEDS],float) for t,_ in COND}
dur = {t: np.array([R[t][s]["near_partition_events"]              for s in SEEDS],float) for t,_ in COND}
cr  = {t: np.array([float(np.mean(R[t][s]["conn_ratios"]))        for s in SEEDS],float) for t,_ in COND}
trv = {t: np.array([R[t][s]["relay_distances"][-1]                for s in SEEDS],float) for t,_ in COND}
frs = {t: [R[t][s]["first_relay_step"]                            for s in SEEDS]        for t,_ in COND}
fd  =     [first_onset(R["A"][s]["fiedler_values"])               for s in SEEDS]

SEP = "─" * 72

# ══════════════════════════════════════════════════════════════════════════════
# 1. Episode count, total duration, connectivity ratio, relay travel
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("1. PER-CONDITION METRICS  (mean ± 95% CI, n=30)")
print(f"   Source: run_simulation() steiner_uav/simulation/run_sim.py")
print(f"   CR source: ConnectivityMonitor.connectivity_ratio() steiner_uav/graph/connectivity.py")
print(f"{SEP}")
print(f"{'':3s}  {'episodes':>20s}  {'duration':>20s}  {'conn ratio':>22s}  {'travel (m)':>20s}")
print(f"{'':3s}  {'mean':>9s}  {'±CI':>9s}  {'mean':>9s}  {'±CI':>9s}  "
      f"{'mean':>10s}  {'±CI':>10s}  {'mean':>9s}  {'±CI':>9s}")
print(f"  {'-'*90}")
for tag, _ in COND:
    print(f"  {tag}"
          f"  {np.mean(ep[tag]):>9.4f}  {ci(ep[tag]):>9.4f}"
          f"  {np.mean(dur[tag]):>9.4f}  {ci(dur[tag]):>9.4f}"
          f"  {np.mean(cr[tag]):>10.7f}  {ci(cr[tag]):>10.7f}"
          f"  {np.mean(trv[tag]):>9.4f}  {ci(trv[tag]):>9.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# 2. Episodes-prevented-per-100m
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("2. EPISODES-PREVENTED-PER-100 m  (relative to A)")
print(f"   Source: relay_distances[-1] (run_sim.py) and per-seed episode count")
print(f"{SEP}")
mean_ep_A = float(np.mean(ep["A"]))
for tag in ("B", "C", "D"):
    prevented  = mean_ep_A - float(np.mean(ep[tag]))
    mean_travel = float(np.mean(trv[tag]))
    eta = prevented / mean_travel * 100.0 if mean_travel > 0 else float("nan")
    print(f"  {tag}:  ep_A={mean_ep_A:.4f}  ep_{tag}={np.mean(ep[tag]):.4f}"
          f"  prevented={prevented:.4f}"
          f"  mean_travel={mean_travel:.4f} m"
          f"  eta={eta:.6f} ep/100 m")

# ══════════════════════════════════════════════════════════════════════════════
# 3. Wilcoxon p-values for connectivity ratio
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("3. WILCOXON SIGNED-RANK  (per-seed CR delta vs A)")
print(f"   Source: scipy.stats.wilcoxon, CR from ConnectivityMonitor.connectivity_ratio()")
print(f"{SEP}")
for tag in ("B", "C", "D"):
    diff = cr[tag] - cr["A"]
    stat, p = wilcoxon(diff)
    print(f"  {tag} vs A:  W={stat:.1f}  p={p:.6e}"
          f"  mean_delta={float(np.mean(diff)):.8f}")

# ══════════════════════════════════════════════════════════════════════════════
# 4. Fraction of seeds with ≥1 episode remaining
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("4. SEEDS WITH ≥1 EPISODE REMAINING  (any relay controller)")
print(f"   Source: episodes() on fiedler_values from run_sim.py")
print(f"{SEP}")
for tag, _ in COND:
    n_pos = int(np.sum(ep[tag] >= 1))
    print(f"  {tag}:  {n_pos}/30 = {n_pos/30:.4f}")
# "any controller" = at least one of B,C,D has ≥1 episode on that seed
any_relay_ge1 = np.array([(ep["B"][i]>=1 or ep["C"][i]>=1 or ep["D"][i]>=1)
                           for i in range(30)])
n_any = int(np.sum(any_relay_ge1))
print(f"  ANY of B/C/D ≥1 ep:  {n_any}/30 = {n_any/30:.4f}")
# best controller per seed
best_ep = np.minimum(np.minimum(ep["B"], ep["C"]), ep["D"])
n_best = int(np.sum(best_ep >= 1))
print(f"  BEST of B/C/D ≥1 ep: {n_best}/30 = {n_best/30:.4f}  (min-episode controller per seed)")
per_seed = list(zip(SEEDS, ep["B"].astype(int), ep["C"].astype(int),
                     ep["D"].astype(int), best_ep.astype(int)))
print(f"  Per-seed (seed, B_ep, C_ep, D_ep, best_ep):")
for row in per_seed:
    print(f"    {row}")

# ══════════════════════════════════════════════════════════════════════════════
# 5. Early-engagement rate
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("5. EARLY-ENGAGEMENT RATE  (first_relay_step < first disconnection)")
print(f"   Source: first_relay_step from run_sim.py; first_onset from fiedler_values")
print(f"{SEP}")
for tag in ("C", "D"):
    early = same = late = no_move = no_disc = 0
    rows = []
    for i, s in enumerate(SEEDS):
        frs_val = frs[tag][i]
        td      = fd[i]
        if frs_val is None:
            no_move += 1; cat = "no_move"
        elif td is None:
            no_disc += 1; cat = "no_disc_A"
        elif frs_val < td:
            early += 1; cat = "EARLY"
        elif frs_val == td:
            same += 1; cat = "same"
        else:
            late += 1; cat = f"late+{frs_val-td}"
        rows.append((s, td, frs_val, cat))
    total_eligible = 30 - no_move - no_disc
    rate = early / 30
    print(f"  {tag}:  early={early}/30 = {rate:.4f}"
          f"  same={same}  late={late}  no_move={no_move}  no_disc_A={no_disc}")
    print(f"       early/eligible(={total_eligible}) = {early/total_eligible:.4f}")
    print(f"       Per-seed (seed, A_first_disc, {tag}_first_move, category):")
    for row in rows:
        print(f"         {row}")

# ══════════════════════════════════════════════════════════════════════════════
# 6. Does C dominate D?
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("6. DOMINATION CHECK:  C vs D")
print(f"   Source: episodes and relay_distances[-1] from run_sim.py")
print(f"{SEP}")
c_ep  = float(np.mean(ep["C"]));  d_ep  = float(np.mean(ep["D"]))
c_dur = float(np.mean(dur["C"])); d_dur = float(np.mean(dur["D"]))
c_trv = float(np.mean(trv["C"])); d_trv = float(np.mean(trv["D"]))
c_cr  = float(np.mean(cr["C"]));  d_cr  = float(np.mean(cr["D"]))
print(f"  Metric         C (mean)      D (mean)    D≥C?")
print(f"  episodes       {c_ep:>10.4f}   {d_ep:>10.4f}   {d_ep >= c_ep}")
print(f"  duration       {c_dur:>10.4f}   {d_dur:>10.4f}   {d_dur >= c_dur}")
print(f"  travel (m)     {c_trv:>10.4f}   {d_trv:>10.4f}   {d_trv >= c_trv}")
print(f"  conn ratio     {c_cr:>10.7f}   {d_cr:>10.7f}   {d_cr <= c_cr}  (D≤C = worse)")
dominated = (d_ep >= c_ep) and (d_trv >= c_trv)
print(f"\n  D dominated by C (episodes ≥ and travel ≥): {dominated}")
print(f"  Per-seed C_ep < D_ep count: {int(np.sum(ep['C'] < ep['D']))}/30")
print(f"  Per-seed C_ep > D_ep count: {int(np.sum(ep['C'] > ep['D']))}/30")
print(f"  Per-seed C_ep == D_ep count: {int(np.sum(ep['C'] == ep['D']))}/30")
print(f"  Per-seed C_trv < D_trv count: {int(np.sum(trv['C'] < trv['D']))}/30")
print(f"  Per-seed C_trv > D_trv count: {int(np.sum(trv['C'] > trv['D']))}/30")
print(f"  Per-seed C_trv == D_trv count: {int(np.sum(trv['C'] == trv['D']))}/30")
print(f"{SEP}\n")
