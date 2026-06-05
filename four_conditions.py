"""
four_conditions.py
==================
Compare four relay controller conditions over seeds 0-29, relay_speed=8 m/s:

  A. No relay
  B. Reactive-MST          trigger=λ₂=0,   target=mst
  C. Anticipatory-LongestLink  trigger=λ₂<0.5, target=longest_link
  D. Anticipatory-FiedlerCut   trigger=λ₂<0.5, target=fiedler_cut

Reports (mean ± 95% CI):
  • Episode count
  • Total duration (disconnected steps)
  • Relay travel (m)

First-onset table (per seed, all four conditions).

Anticipatory check: confirm conditions C and D first move the relay
BEFORE mission λ₂ first hits 0 (i.e., first_relay_step < first_disconnect_step).
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from steiner_uav.simulation.run_sim import run_simulation

SEEDS       = list(range(30))
RELAY_SPEED = 8.0

CONDITIONS = [
    ("A", dict(relay_enabled=False),
     "No relay"),
    ("B", dict(relay_enabled=True, relay_trigger="disconnected",   target_heuristic="mst"),
     "Reactive-MST        (λ₂=0,  mst)"),
    ("C", dict(relay_enabled=True, relay_trigger="near_partition", target_heuristic="longest_link"),
     "Anticip.-LongestLink(λ₂<0.5,ll)"),
    ("D", dict(relay_enabled=True, relay_trigger="near_partition", target_heuristic="fiedler_cut"),
     "Anticip.-FiedlerCut (λ₂<0.5,fc)"),
]


# ── helpers ───────────────────────────────────────────────────────────────────

def get_episodes(fv):
    episodes, start = [], None
    for t, v in enumerate(fv):
        if v == 0.0:
            if start is None:
                start = t
        else:
            if start is not None:
                episodes.append((start, t - 1))
                start = None
    if start is not None:
        episodes.append((start, len(fv) - 1))
    return episodes


def first_onset(fv):
    for t, v in enumerate(fv):
        if v == 0.0:
            return t
    return None


def ci95(arr):
    a = np.asarray(arr, dtype=float)
    return 1.96 * float(np.std(a, ddof=1)) / np.sqrt(len(a))


# ── run all conditions ────────────────────────────────────────────────────────

print("Running 4 conditions × 30 seeds ...")
results = {}
for tag, kwargs, label in CONDITIONS:
    results[tag] = {}
    for seed in SEEDS:
        results[tag][seed] = run_simulation(
            seed=seed, verbose=False, relay_speed=RELAY_SPEED, **kwargs
        )
    print(f"  [{tag}] {label} — done.")


# ═══════════════════════════════════════════════════════════════════════════════
# TABLE 1 – Summary metrics (mean ± 95% CI)
# ═══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*82}")
print("  TABLE 1 — EPISODE COUNT, DURATION, RELAY TRAVEL  (mean ± 95% CI, n=30)")
print(f"{'='*82}")
hdr = f"  {'Condition':<38}  {'Episodes':>14}  {'Duration':>14}  {'Travel (m)':>12}"
print(hdr)
print(f"  {'-'*78}")

for tag, kwargs, label in CONDITIONS:
    r = results[tag]
    eps   = np.array([len(get_episodes(r[s]["fiedler_values"])) for s in SEEDS], dtype=float)
    durs  = np.array([sum(1 for v in r[s]["fiedler_values"] if v == 0.0) for s in SEEDS], dtype=float)
    trav  = np.array([r[s]["relay_distances"][-1] for s in SEEDS], dtype=float)
    print(f"  {tag}. {label:<34}  "
          f"{np.mean(eps):>5.1f} ±{ci95(eps):>5.1f}   "
          f"{np.mean(durs):>5.1f} ±{ci95(durs):>5.1f}   "
          f"{np.mean(trav):>6.0f} ±{ci95(trav):>5.0f}")

print(f"{'='*82}")


# ═══════════════════════════════════════════════════════════════════════════════
# TABLE 2 – First-onset timestep, all four conditions
# ═══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*72}")
print("  TABLE 2 — FIRST DISCONNECTION ONSET TIMESTEP (per seed, realised λ₂)")
print(f"{'='*72}")
print(f"  {'Seed':>4}  {'A':>8}  {'B':>8}  {'C':>8}  {'D':>8}  "
      f"{'C=A?':>6}  {'D=A?':>6}")
print(f"  {'-'*58}")

c_mismatches = d_mismatches = 0
for seed in SEEDS:
    ta = first_onset(results["A"][seed]["fiedler_values"])
    tb = first_onset(results["B"][seed]["fiedler_values"])
    tc = first_onset(results["C"][seed]["fiedler_values"])
    td = first_onset(results["D"][seed]["fiedler_values"])

    def fmt(x): return str(x) if x is not None else "—"

    ca = (ta == tc); da = (ta == td)
    if not ca: c_mismatches += 1
    if not da: d_mismatches += 1
    print(f"  {seed:>4}  {fmt(ta):>8}  {fmt(tb):>8}  {fmt(tc):>8}  {fmt(td):>8}  "
          f"{'YES' if ca else 'NO':>6}  {'YES' if da else 'NO':>6}")

print(f"  {'-'*58}")
print(f"  C vs A mismatches: {c_mismatches}/30    D vs A mismatches: {d_mismatches}/30")
print(f"{'='*72}")


# ═══════════════════════════════════════════════════════════════════════════════
# TABLE 3 – Anticipatory engagement check
# For C and D: confirm first_relay_step < first disconnection step (no-relay λ₂=0)
# ═══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*80}")
print("  TABLE 3 — ANTICIPATORY ENGAGEMENT CHECK")
print("  (first_relay_step must be < first mission disconnection step for C and D)")
print(f"{'='*80}")
print(f"\n  {'Seed':>4}  {'1st disc (A)':>14}  {'C 1st move':>12}  {'C early?':>9}  "
      f"{'D 1st move':>12}  {'D early?':>9}")
print(f"  {'-'*66}")

c_early = d_early = 0
c_late  = d_late  = 0
c_never = d_never = 0

for seed in SEEDS:
    t_disc = first_onset(results["A"][seed]["fiedler_values"])  # mission first disconnect
    frs_c  = results["C"][seed]["first_relay_step"]
    frs_d  = results["D"][seed]["first_relay_step"]

    def status(frs, t_disc):
        if frs is None:
            return "—", "NO MOVE"
        if t_disc is None:
            return str(frs), "N/A"
        if frs < t_disc:
            return str(frs), "YES"
        return str(frs), f"NO(Δ={frs-t_disc:+d})"

    sc, ec = status(frs_c, t_disc)
    sd, ed = status(frs_d, t_disc)

    if ec == "YES":   c_early += 1
    elif ec == "NO MOVE": c_never += 1
    else: c_late += 1

    if ed == "YES":   d_early += 1
    elif ed == "NO MOVE": d_never += 1
    else: d_late += 1

    print(f"  {seed:>4}  {str(t_disc) if t_disc is not None else '—':>14}  "
          f"{sc:>12}  {ec:>9}  {sd:>12}  {ed:>9}")

print(f"  {'-'*66}")
print(f"\n  C (LongestLink):  early={c_early}/30  late/same={c_late}/30  never={c_never}/30")
print(f"  D (FiedlerCut):   early={d_early}/30  late/same={d_late}/30  never={d_never}/30")

print()
for tag, label, early, late, never in [
    ("C", "Anticipatory-LongestLink", c_early, c_late, c_never),
    ("D", "Anticipatory-FiedlerCut",  d_early, d_late, d_never),
]:
    if early == 30:
        verdict = "CONFIRMED: relay always moves before first disconnection."
    elif early == 0 and never == 0:
        verdict = "FAILED: relay never moves before first disconnection — actuator not engaging."
    elif never > 0:
        verdict = f"PARTIAL: {early} seeds early, {never} seeds relay never moved."
    else:
        verdict = f"PARTIAL: {early}/30 seeds early, {late} seeds at/after disconnect."
    print(f"  {tag} ({label}): {verdict}")

print(f"\n{'='*80}\n")
