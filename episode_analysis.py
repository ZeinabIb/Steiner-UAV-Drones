"""
episode_analysis.py
===================
Three-part analysis of no-relay vs reactive relay (seeds 0-29, relay_speed=8 m/s):

  Part 1 – First onset: do first disconnection timesteps match between conditions?
  Part 2 – Prevented episodes: were they short/long, and was relay already loitering?
  Part 3 – Centroid-return idle policy: does episode count change vs hold policy?
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from steiner_uav.simulation.run_sim import run_simulation

SEEDS = list(range(30))
RELAY_SPEED = 8.0


# ── helpers ──────────────────────────────────────────────────────────────────

def get_episodes(fiedler_values):
    """Maximal contiguous runs of lam2 == 0 → list of (t_start, t_end)."""
    episodes, start = [], None
    for t, fv in enumerate(fiedler_values):
        if fv == 0.0:
            if start is None:
                start = t
        else:
            if start is not None:
                episodes.append((start, t - 1))
                start = None
    if start is not None:
        episodes.append((start, len(fiedler_values) - 1))
    return episodes


def first_onset(fiedler_values):
    for t, fv in enumerate(fiedler_values):
        if fv == 0.0:
            return t
    return None


def ci95(arr):
    return 1.96 * float(np.std(arr, ddof=1)) / np.sqrt(len(arr))


def run_condition(relay_enabled, idle_policy="hold", label=""):
    out = {}
    for seed in SEEDS:
        out[seed] = run_simulation(
            relay_enabled=relay_enabled, seed=seed,
            verbose=False, relay_speed=RELAY_SPEED,
            idle_policy=idle_policy,
        )
    print(f"  [{label}] done.")
    return out


# ── run simulations ───────────────────────────────────────────────────────────

print("Running simulations (3 conditions × 30 seeds) ...")
res_nr   = run_condition(relay_enabled=False, label="no-relay      ")
res_hold = run_condition(relay_enabled=True,  idle_policy="hold",     label="relay/hold    ")
res_cent = run_condition(relay_enabled=True,  idle_policy="centroid", label="relay/centroid")


# ═══════════════════════════════════════════════════════════════════════════════
# PART 1 – First onset comparison
# ═══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*68}")
print("  PART 1 — FIRST DISCONNECTION ONSET (no-relay vs relay/hold)")
print(f"{'='*68}")
print(f"  {'Seed':>4}  {'No-relay':>10}  {'Relay':>8}  {'Match':>6}")
print(f"  {'-'*36}")

mismatches = []
for seed in SEEDS:
    t_nr = first_onset(res_nr[seed]["fiedler_values"])
    t_rl = first_onset(res_hold[seed]["fiedler_values"])
    match = (t_nr == t_rl)
    flag = "  <-- DIFFERS" if not match else ""
    nr_str = str(t_nr) if t_nr is not None else "none"
    rl_str = str(t_rl) if t_rl is not None else "none"
    print(f"  {seed:>4}  {nr_str:>10}  {rl_str:>8}  {'YES' if match else 'NO':>6}{flag}")
    if not match:
        mismatches.append((seed, t_nr, t_rl))

print(f"  {'-'*36}")
if not mismatches:
    print(f"\n  All 30 seeds: first onset identical in both conditions. OK.")
else:
    print(f"\n  {len(mismatches)} seed(s) with differing first onset:")
    for seed, t_nr, t_rl in mismatches:
        if t_rl is None:
            desc = f"relay NEVER disconnects (first no-relay onset t={t_nr})"
        elif t_nr is None:
            desc = f"no-relay never disconnects (?)"
        elif t_rl > t_nr:
            desc = f"relay DELAYS onset: t={t_nr} → t={t_rl} (+{t_rl - t_nr} steps)"
        else:
            desc = f"relay causes EARLIER onset: t={t_nr} → t={t_rl}"
        print(f"    seed {seed:2d}: {desc}")

    print()
    print("  ROOT CAUSE: The relay trigger is λ₂ < 0.5 (near-partition WARNING),")
    print("  not λ₂ = 0 (actual disconnection). This gives the relay a multi-step")
    print("  warning window before the first onset. If the relay travels far enough")
    print("  in that window to bridge the first gap, the realized topology never")
    print("  hits λ₂ = 0 on that episode — preventing or delaying the first onset.")
    print()
    print("  This is not a code error, but it violates the 'purely reactive' assumption:")
    print("  the relay is effectively semi-anticipatory via the near-partition threshold.")


# ═══════════════════════════════════════════════════════════════════════════════
# PART 2 – Prevented episode characterisation
# ═══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*68}")
print("  PART 2 — PREVENTED EPISODE CHARACTERISATION (relay/hold condition)")
print(f"{'='*68}")

rows = []  # (seed, t_start, t_end, dur, loitering)
for seed in SEEDS:
    fv_nr  = res_nr[seed]["fiedler_values"]
    fv_rl  = res_hold[seed]["fiedler_values"]
    rc_rl  = res_hold[seed]["relay_counts"]   # 1 if relay deployed, 0 if not

    for (t_start, t_end) in get_episodes(fv_nr):
        # Prevented = no λ₂==0 in relay condition over the same window
        prevented = not any(fv_rl[t] == 0.0 for t in range(t_start, t_end + 1))
        if prevented:
            dur       = t_end - t_start + 1
            loitering = (rc_rl[t_start] > 0)   # relay already in field at onset
            rows.append((seed, t_start, t_end, dur, loitering))

short = [(r) for r in rows if r[3] <= 3]
long_ = [(r) for r in rows if r[3] >  3]
loit_short = sum(1 for r in short if r[4])
loit_long  = sum(1 for r in long_ if r[4])

print(f"\n  Total prevented episodes : {len(rows)}")
print(f"  Short (≤3 steps)         : {len(short)}  — {loit_short} with relay loitering at onset")
print(f"  Long  (>3 steps)         : {len(long_)}  — {loit_long} with relay loitering at onset")
print()
print(f"  'Loitering' = relay already deployed (relay_counts > 0) at the first step")
print(f"  of the no-relay episode, meaning it held position from a prior dispatch.")
print()
print(f"  {'Seed':>4}  {'t_start':>8}  {'t_end':>6}  {'Dur':>4}  {'Loitering':>10}  {'Class':>6}")
print(f"  {'-'*48}")
for (seed, t_start, t_end, dur, loit) in rows:
    cls  = "short" if dur <= 3 else "long"
    lstr = "YES"   if loit     else "NO"
    print(f"  {seed:>4}  {t_start:>8}  {t_end:>6}  {dur:>4}  {lstr:>10}  {cls:>6}")


# ═══════════════════════════════════════════════════════════════════════════════
# PART 3 – Centroid-return idle policy
# ═══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*68}")
print("  PART 3 — CENTROID-RETURN IDLE POLICY vs HOLD")
print(f"{'='*68}")

ep_hold = np.array([len(get_episodes(res_hold[s]["fiedler_values"])) for s in SEEDS])
ep_cent = np.array([len(get_episodes(res_cent[s]["fiedler_values"])) for s in SEEDS])

print(f"\n  {'Policy':<24}  {'Mean episodes':>14}  {'95% CI':>10}")
print(f"  {'-'*52}")
print(f"  {'Hold position':<24}  {np.mean(ep_hold):>14.1f}  ±{ci95(ep_hold):>8.1f}")
print(f"  {'Return to centroid':<24}  {np.mean(ep_cent):>14.1f}  ±{ci95(ep_cent):>8.1f}")

delta = float(np.mean(ep_cent)) - float(np.mean(ep_hold))
print(f"\n  Difference (centroid − hold): {delta:+.1f} episodes/seed")

# Per-seed breakdown
print(f"\n  Per-seed episode counts (hold vs centroid):")
print(f"  {'Seed':>4}  {'Hold':>6}  {'Centroid':>10}  {'Δ':>4}")
print(f"  {'-'*30}")
for seed in SEEDS:
    h = ep_hold[seed]
    c = ep_cent[seed]
    print(f"  {seed:>4}  {h:>6}  {c:>10}  {c - h:>+4}")

print()
if delta > 0.4:
    verdict = ("Centroid-return INCREASES episode count — the relay loses its loitered "
               "position and misses gaps it would have covered. Incidental coverage "
               "(loitering from prior dispatch) IS the prevention mechanism; confirmed.")
elif delta < -0.4:
    verdict = ("Centroid-return REDUCES episode count — returning to centroid improves "
               "coverage (unexpected; centroid may be a better resting position).")
else:
    verdict = ("No meaningful change — loitering position is NOT the primary prevention "
               "mechanism; the relay's active movement explains the reductions.")
print(f"  {verdict}")
print()
