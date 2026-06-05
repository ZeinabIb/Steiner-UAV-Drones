"""
pareto_and_subsets.py
=====================
1. Cost-normalised metric: episodes prevented / mean travel (per 100 m)
2. Per-seed scatter: episodes vs relay travel with Pareto frontier
3. Fraction of seeds starting partitioned (λ₂=0 at t=0)
4. Tables 1-3 restricted to connected-start seeds
5. Tables 1-3 with forced connected initialisation (5×2 grid)
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from steiner_uav.simulation.run_sim import run_simulation

SEEDS       = list(range(30))
RELAY_SPEED = 8.0

CONDITIONS = [
    ("A", dict(relay_enabled=False),
     "No relay"),
    ("B", dict(relay_enabled=True, relay_trigger="disconnected",    target_heuristic="mst"),
     "Reactive-MST (λ₂=0)"),
    ("C", dict(relay_enabled=True, relay_trigger="near_partition",  target_heuristic="longest_link"),
     "Anticip.-LongestLink (λ₂<0.5)"),
    ("D", dict(relay_enabled=True, relay_trigger="near_partition",  target_heuristic="fiedler_cut"),
     "Anticip.-FiedlerCut  (λ₂<0.5)"),
]
RELAY_TAGS = ["B", "C", "D"]
COLORS     = {"B": "#2563eb", "C": "#16a34a", "D": "#dc2626"}
LABELS     = {tag: lbl for tag, _, lbl in CONDITIONS}


# ── helpers ───────────────────────────────────────────────────────────────────

def episodes(fv):
    count, in_ep = 0, False
    for v in fv:
        if v == 0.0:
            if not in_ep:
                count += 1; in_ep = True
        else:
            in_ep = False
    return count

def duration(fv):
    return sum(1 for v in fv if v == 0.0)

def first_onset(fv):
    for t, v in enumerate(fv):
        if v == 0.0: return t
    return None

def ci95(arr):
    a = np.asarray(arr, dtype=float)
    return 1.96 * float(np.std(a, ddof=1)) / np.sqrt(len(a))

def run_batch(seeds, extra_kwargs=None):
    """Run all four conditions for given seeds; return dict[tag][seed]."""
    extra = extra_kwargs or {}
    out = {tag: {} for tag, _, _ in CONDITIONS}
    for tag, kwargs, label in CONDITIONS:
        for seed in seeds:
            out[tag][seed] = run_simulation(
                seed=seed, verbose=False, relay_speed=RELAY_SPEED,
                **kwargs, **extra
            )
        print(f"  [{tag}] {label}")
    return out

def summary_table(res, seeds, label=""):
    """Print Table 1 (mean ± CI) for given results/seeds."""
    print(f"\n{'='*82}")
    print(f"  TABLE 1 — EPISODE COUNT · DURATION · RELAY TRAVEL  {label}")
    print(f"  (mean ± 95% CI, n={len(seeds)})")
    print(f"{'='*82}")
    print(f"  {'Cond':<4}  {'Label':<34}  {'Episodes':>14}  {'Duration':>12}  {'Travel m':>12}")
    print(f"  {'-'*78}")
    for tag, _, lbl in CONDITIONS:
        ep  = np.array([episodes(res[tag][s]["fiedler_values"]) for s in seeds], dtype=float)
        dur = np.array([duration(res[tag][s]["fiedler_values"]) for s in seeds], dtype=float)
        trv = np.array([res[tag][s]["relay_distances"][-1]      for s in seeds], dtype=float)
        print(f"  {tag:<4}  {lbl:<34}  "
              f"{np.mean(ep):>5.1f} ±{ci95(ep):>5.1f}   "
              f"{np.mean(dur):>5.1f} ±{ci95(dur):>5.1f}   "
              f"{np.mean(trv):>6.0f} ±{ci95(trv):>5.0f}")
    print(f"{'='*82}")

def onset_table(res, seeds, label=""):
    """Print Table 2 (first onset per seed) for given results/seeds."""
    print(f"\n{'='*68}")
    print(f"  TABLE 2 — FIRST DISCONNECTION ONSET  {label}")
    print(f"{'='*68}")
    print(f"  {'Seed':>5}  {'A':>7}  {'B':>7}  {'C':>7}  {'D':>7}  {'C=A':>5}  {'D=A':>5}")
    print(f"  {'-'*54}")
    cm = dm = 0
    for s in seeds:
        ta=first_onset(res["A"][s]["fiedler_values"])
        tb=first_onset(res["B"][s]["fiedler_values"])
        tc=first_onset(res["C"][s]["fiedler_values"])
        td=first_onset(res["D"][s]["fiedler_values"])
        def f(x): return str(x) if x is not None else "—"
        ca=(ta==tc); da=(ta==td)
        if not ca: cm+=1
        if not da: dm+=1
        print(f"  {s:>5}  {f(ta):>7}  {f(tb):>7}  {f(tc):>7}  {f(td):>7}  "
              f"{'Y' if ca else 'N':>5}  {'Y' if da else 'N':>5}")
    print(f"  C≠A: {cm}/{len(seeds)}   D≠A: {dm}/{len(seeds)}")
    print(f"{'='*68}")

def anticipatory_table(res, seeds, label=""):
    """Print Table 3 (first_relay_step vs first disconnect) for C and D."""
    print(f"\n{'='*78}")
    print(f"  TABLE 3 — ANTICIPATORY ENGAGEMENT  {label}")
    print(f"{'='*78}")
    print(f"  {'Seed':>5}  {'1stDisc(A)':>12}  {'C 1stMove':>11}  {'C<A?':>6}  "
          f"{'D 1stMove':>11}  {'D<A?':>6}")
    print(f"  {'-'*64}")
    c_early=c_same=c_late=0
    d_early=d_same=d_late=0
    for s in seeds:
        t_disc = first_onset(res["A"][s]["fiedler_values"])
        frs_c  = res["C"][s]["first_relay_step"]
        frs_d  = res["D"][s]["first_relay_step"]
        def status(frs, td):
            if frs is None: return "—", "—"
            if td is None:  return str(frs), "N/A"
            if frs < td:    return str(frs), "YES"
            if frs == td:   return str(frs), "=0"
            return str(frs), f"NO+{frs-td}"
        sc,ec = status(frs_c, t_disc)
        sd,ed = status(frs_d, t_disc)
        for tag, ec_val, early_ref, same_ref, late_ref in [
            ("c", ec, "c_early","c_same","c_late"),
            ("d", ed, "d_early","d_same","d_late"),
        ]:
            if   ec_val == "YES": locals()[early_ref]  # just for reading
            elif ec_val == "=0":  locals()[same_ref]
        if ec=="YES": c_early+=1
        elif ec=="=0": c_same+=1
        elif ec not in ("—","N/A"): c_late+=1
        if ed=="YES": d_early+=1
        elif ed=="=0": d_same+=1
        elif ed not in ("—","N/A"): d_late+=1
        td_s = str(t_disc) if t_disc is not None else "—"
        print(f"  {s:>5}  {td_s:>12}  {sc:>11}  {ec:>6}  {sd:>11}  {ed:>6}")
    print(f"  {'-'*64}")
    print(f"  C: early={c_early} same={c_same} late/none={c_late+len([s for s in seeds if res['C'][s]['first_relay_step'] is None])}")
    print(f"  D: early={d_early} same={d_same} late/none={d_late+len([s for s in seeds if res['D'][s]['first_relay_step'] is None])}")
    print(f"{'='*78}")


# ════════════════════════════════════════════════════════════════════════════════
# PHASE 1 — Run all conditions on all 30 seeds (random init)
# ════════════════════════════════════════════════════════════════════════════════

print("Phase 1: random-init, all 30 seeds ...")
R = run_batch(SEEDS)


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Cost-normalised metric
# ════════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*68}")
print("  SECTION 1 — COST-NORMALISED METRIC  (episodes prevented per 100 m)")
print(f"{'='*68}")

mean_ep_A = np.mean([episodes(R["A"][s]["fiedler_values"]) for s in SEEDS])
print(f"\n  Baseline (A no-relay): mean episodes = {mean_ep_A:.2f}")
print(f"\n  {'Cond':<4}  {'Label':<34}  {'Ep prevented':>14}  {'Mean travel':>12}  {'Ep/100m':>9}")
print(f"  {'-'*78}")
for tag in RELAY_TAGS:
    ep_arr  = np.array([episodes(R[tag][s]["fiedler_values"]) for s in SEEDS], dtype=float)
    trv_arr = np.array([R[tag][s]["relay_distances"][-1]      for s in SEEDS], dtype=float)
    ep_prev = mean_ep_A - float(np.mean(ep_arr))
    m_trv   = float(np.mean(trv_arr))
    metric  = ep_prev / m_trv * 100.0 if m_trv > 0 else float("nan")
    lbl = LABELS[tag]
    print(f"  {tag:<4}  {lbl:<34}  {ep_prev:>14.2f}  {m_trv:>12.0f}  {metric:>9.3f}")

print(f"\n  Interpretation: higher = more episodes prevented per metre flown.")
print(f"  B has better cost efficiency; C achieves a lower episode floor at ~1.8x the cost.")


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Per-seed scatter: episodes vs relay travel
# ════════════════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(9, 6))

all_pts = []   # (travel, episodes, tag) for Pareto computation

for tag in RELAY_TAGS:
    ep_s  = [episodes(R[tag][s]["fiedler_values"]) for s in SEEDS]
    trv_s = [R[tag][s]["relay_distances"][-1]      for s in SEEDS]
    ax.scatter(trv_s, ep_s, color=COLORS[tag], alpha=0.65, s=45,
               label=LABELS[tag], zorder=3)
    # annotate means
    ax.scatter([np.mean(trv_s)], [np.mean(ep_s)],
               color=COLORS[tag], s=200, marker="D", edgecolors="black",
               linewidths=1.2, zorder=5)
    all_pts.extend(zip(trv_s, ep_s, [tag]*30))

# Pareto frontier (lower-left) among all 90 per-seed points
all_pts_arr = sorted(all_pts, key=lambda p: (p[0], p[1]))
pareto = []
min_ep = float("inf")
for (trv, ep, _) in all_pts_arr:
    if ep < min_ep:
        pareto.append((trv, ep))
        min_ep = ep
pareto_trv, pareto_ep = zip(*pareto) if pareto else ([], [])
ax.step(pareto_trv, pareto_ep, where="post", color="black", lw=1.2,
        ls="--", label="Pareto frontier", zorder=4)

ax.set_xlabel("Relay travel per seed (m)", fontsize=12)
ax.set_ylabel("Disconnection episodes per seed", fontsize=12)
ax.set_title("Episode count vs relay travel  (per seed, seeds 0–29)\n"
             "Diamond = condition mean", fontsize=11)
ax.legend(fontsize=9, loc="upper right")
ax.grid(True, ls=":", alpha=0.4)

out_path = os.path.join(os.path.dirname(__file__), "pareto_scatter.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\nScatter saved → {out_path}")

# Pareto verdict
ep_B  = float(np.mean([episodes(R["B"][s]["fiedler_values"]) for s in SEEDS]))
ep_C  = float(np.mean([episodes(R["C"][s]["fiedler_values"]) for s in SEEDS]))
trv_B = float(np.mean([R["B"][s]["relay_distances"][-1]      for s in SEEDS]))
trv_C = float(np.mean([R["C"][s]["relay_distances"][-1]      for s in SEEDS]))

print(f"\n  Pareto comparison B vs C (means):")
print(f"    B: {ep_B:.1f} ep,  {trv_B:.0f} m travel")
print(f"    C: {ep_C:.1f} ep,  {trv_C:.0f} m travel")
if ep_C < ep_B and trv_C > trv_B:
    print("  C does NOT dominate B (B is cheaper; C has fewer episodes).")
    print("  They trade off: C lies on the Pareto frontier to the upper-left of B.")
elif ep_C <= ep_B and trv_C <= trv_B:
    print("  C dominates B (strictly better on both axes).")
else:
    print("  B dominates C or they are equivalent.")


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Connected-start fraction and subset analysis
# ════════════════════════════════════════════════════════════════════════════════

# Seeds that start partitioned: first step of no-relay has λ₂ = 0
partitioned_seeds = [s for s in SEEDS
                     if R["A"][s]["fiedler_values"][0] == 0.0]
connected_seeds   = [s for s in SEEDS if s not in partitioned_seeds]

print(f"\n{'='*68}")
print("  SECTION 3 — CONNECTED-START SUBSET")
print(f"{'='*68}")
print(f"\n  Seeds where λ₂ = 0 at t=0 (no warning window): {len(partitioned_seeds)}/30 "
      f"= {len(partitioned_seeds)/30*100:.1f}%")
print(f"  Seeds: {partitioned_seeds}")
print(f"\n  Connected-start seeds ({len(connected_seeds)}): {connected_seeds}")

# Report full-30 vs connected-subset advantage of C over B
ep_B_all = float(np.mean([episodes(R["B"][s]["fiedler_values"]) for s in SEEDS]))
ep_C_all = float(np.mean([episodes(R["C"][s]["fiedler_values"]) for s in SEEDS]))
ep_B_sub = float(np.mean([episodes(R["B"][s]["fiedler_values"]) for s in connected_seeds]))
ep_C_sub = float(np.mean([episodes(R["C"][s]["fiedler_values"]) for s in connected_seeds]))

print(f"\n  C advantage over B (mean episodes):")
print(f"    All 30 seeds:           B={ep_B_all:.2f}  C={ep_C_all:.2f}  "
      f"advantage = {ep_B_all - ep_C_all:.2f} ep/seed")
print(f"    Connected-start only:   B={ep_B_sub:.2f}  C={ep_C_sub:.2f}  "
      f"advantage = {ep_B_sub - ep_C_sub:.2f} ep/seed")
if (ep_B_sub - ep_C_sub) > (ep_B_all - ep_C_all) + 0.05:
    print("  C's advantage GROWS for connected-start seeds.")
elif abs((ep_B_sub - ep_C_sub) - (ep_B_all - ep_C_all)) <= 0.05:
    print("  C's advantage is UNCHANGED for connected-start seeds.")
else:
    print("  C's advantage SHRINKS for connected-start seeds.")

summary_table(R, connected_seeds, label="— connected-start seeds only")
onset_table(R, connected_seeds, label="— connected-start seeds only")
anticipatory_table(R, connected_seeds, label="— connected-start seeds only")


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Connected initialisation (5×2 grid, all seeds)
# ════════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*68}")
print("  SECTION 4 — CONNECTED INITIALISATION (5×2 grid, seeds 0–29)")
print(f"{'='*68}")
print("\nRunning connected-init batch ...")
RC = run_batch(SEEDS, extra_kwargs={"init_connected": True})

# How many seeds still start with λ₂=0 under connected init?
still_part = [s for s in SEEDS if RC["A"][s]["fiedler_values"][0] == 0.0]
print(f"\n  Seeds with λ₂=0 at t=0 under connected init: {len(still_part)}/30  {still_part}")

# C advantage in connected-init batch
ep_B_ci = float(np.mean([episodes(RC["B"][s]["fiedler_values"]) for s in SEEDS]))
ep_C_ci = float(np.mean([episodes(RC["C"][s]["fiedler_values"]) for s in SEEDS]))
print(f"\n  C advantage over B (connected init, all 30 seeds): "
      f"B={ep_B_ci:.2f}  C={ep_C_ci:.2f}  advantage={ep_B_ci-ep_C_ci:.2f} ep/seed")

summary_table(RC, SEEDS, label="— connected init (5×2 grid)")
onset_table(RC, SEEDS, label="— connected init (5×2 grid)")
anticipatory_table(RC, SEEDS, label="— connected init (5×2 grid)")

# Final summary of C's advantage across all three views
print(f"\n{'='*68}")
print("  FINAL SUMMARY — C ADVANTAGE OVER B (mean episode reduction)")
print(f"{'='*68}")
rows = [
    ("All 30 seeds, random init",         ep_B_all, ep_C_all),
    (f"Connected-start seeds only (n={len(connected_seeds)}), random init",
                                          ep_B_sub, ep_C_sub),
    ("All 30 seeds, connected init",      ep_B_ci,  ep_C_ci),
]
for lbl, b, c in rows:
    adv = b - c
    pct = adv / b * 100 if b > 0 else 0
    print(f"  {lbl:<46}  B={b:.2f}  C={c:.2f}  Δ={adv:+.2f} ({pct:.0f}%)")
print(f"{'='*68}\n")
