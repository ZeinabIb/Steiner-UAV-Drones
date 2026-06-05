"""
three_conditions.py
===================
Compare three controller conditions over seeds 0-29, relay_speed=8 m/s:
  A. No relay
  B. Truly-reactive  – relay triggers only when mission λ₂ = 0
  C. Threshold-anticipatory – relay triggers when mission λ₂ < 0.5  (existing)

Reports per condition (mean ± 95% CI):
  • Episode count  – distinct maximal runs of λ₂ = 0
  • Total duration – total disconnected steps
  • First-onset timestep (per seed, plus mismatch check for B vs A)
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from steiner_uav.simulation.run_sim import run_simulation

SEEDS       = list(range(30))
RELAY_SPEED = 8.0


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


def run_all(relay_enabled, relay_trigger="near_partition", label=""):
    out = {}
    for seed in SEEDS:
        out[seed] = run_simulation(
            relay_enabled=relay_enabled,
            seed=seed,
            verbose=False,
            relay_speed=RELAY_SPEED,
            idle_policy="hold",
            relay_trigger=relay_trigger,
        )
    print(f"  [{label}] done.")
    return out


# ── run ───────────────────────────────────────────────────────────────────────

print("Running 3 conditions × 30 seeds ...")
res = {
    "A_no_relay":     run_all(relay_enabled=False,                             label="A no-relay          "),
    "B_reactive":     run_all(relay_enabled=True,  relay_trigger="disconnected", label="B truly-reactive    "),
    "C_anticipatory": run_all(relay_enabled=True,  relay_trigger="near_partition", label="C threshold-anticip."),
}

CONDITIONS = [
    ("A", "A_no_relay",     "No relay"),
    ("B", "B_reactive",     "Truly-reactive  (λ₂=0)"),
    ("C", "C_anticipatory", "Threshold-anticip. (λ₂<0.5)"),
]


# ══════════════════════════════════════════════════════════════════════════════
# TABLE 1 – Episode count and total duration
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*72}")
print("  TABLE 1 — EPISODE COUNT AND TOTAL DURATION  (mean ± 95% CI, n=30)")
print(f"{'='*72}")
print(f"  {'Condition':<34}  {'Episodes':>16}  {'Duration':>16}")
print(f"  {'-'*68}")

for (tag, key, label) in CONDITIONS:
    eps  = np.array([len(get_episodes(res[key][s]["fiedler_values"])) for s in SEEDS], dtype=float)
    durs = np.array([sum(1 for v in res[key][s]["fiedler_values"] if v == 0.0) for s in SEEDS], dtype=float)
    print(f"  {tag}. {label:<30}  "
          f"{np.mean(eps):>6.1f} ± {ci95(eps):>5.1f}   "
          f"{np.mean(durs):>6.1f} ± {ci95(durs):>5.1f}")

print(f"{'='*72}")


# ══════════════════════════════════════════════════════════════════════════════
# TABLE 2 – First-onset times, all three conditions
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*72}")
print("  TABLE 2 — FIRST DISCONNECTION ONSET TIMESTEP (per seed)")
print(f"{'='*72}")
print(f"  {'Seed':>4}  {'A No-relay':>12}  {'B Reactive':>12}  {'C Anticip.':>12}  "
      f"{'B=A?':>6}  {'C=A?':>6}")
print(f"  {'-'*64}")

b_mismatches = []
c_mismatches = []

for seed in SEEDS:
    t_a = first_onset(res["A_no_relay"][seed]["fiedler_values"])
    t_b = first_onset(res["B_reactive"][seed]["fiedler_values"])
    t_c = first_onset(res["C_anticipatory"][seed]["fiedler_values"])

    b_match = (t_a == t_b)
    c_match = (t_a == t_c)

    sa = str(t_a) if t_a is not None else "—"
    sb = str(t_b) if t_b is not None else "—"
    sc = str(t_c) if t_c is not None else "—"

    print(f"  {seed:>4}  {sa:>12}  {sb:>12}  {sc:>12}  "
          f"{'YES' if b_match else 'NO':>6}  {'YES' if c_match else 'NO':>6}")

    if not b_match:
        b_mismatches.append((seed, t_a, t_b))
    if not c_match:
        c_mismatches.append((seed, t_a, t_c))

print(f"  {'-'*64}")


# ── Verdict on B (truly-reactive) ────────────────────────────────────────────
print(f"\n  B (truly-reactive) first-onset mismatches vs A: {len(b_mismatches)}")
if not b_mismatches:
    print("    All 30 seeds match exactly. Truly-reactive relay never affects first onset. CONFIRMED.")
else:
    for seed, t_a, t_b in b_mismatches:
        if t_b is None:
            desc = f"relay never disconnects (no-relay onset t={t_a})"
        elif t_a is None:
            desc = "no-relay never disconnects (?)"
        elif t_b > t_a:
            desc = f"relay DELAYS onset t={t_a}→{t_b} (+{t_b - t_a} steps)"
        else:
            desc = f"relay causes EARLIER onset t={t_a}→{t_b}"
        print(f"    seed {seed:2d}: {desc}")

    # Diagnose whether mismatch is at the very first triggered step
    print()
    print("    DIAGNOSIS: On the first step where mission λ₂ = 0, the relay spawns at")
    print("    centroid and moves 8 m toward the Steiner target.  If that single step")
    print("    suffices to bridge the gap, the realised topology has λ₂ > 0 at onset,")
    print("    preventing the first partition event even with trigger = disconnected.")


# ── Verdict on C (threshold-anticipatory) ────────────────────────────────────
print(f"\n  C (threshold-anticipatory) first-onset mismatches vs A: {len(c_mismatches)}")
if not c_mismatches:
    print("    All 30 seeds match.")
else:
    for seed, t_a, t_c in c_mismatches:
        sc = str(t_c) if t_c is not None else "never"
        print(f"    seed {seed:2d}: no-relay t={t_a}  anticipatory t={sc}")


# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

eps_a  = np.array([len(get_episodes(res["A_no_relay"][s]["fiedler_values"]))     for s in SEEDS], dtype=float)
eps_b  = np.array([len(get_episodes(res["B_reactive"][s]["fiedler_values"]))     for s in SEEDS], dtype=float)
eps_c  = np.array([len(get_episodes(res["C_anticipatory"][s]["fiedler_values"])) for s in SEEDS], dtype=float)
dur_a  = np.array([sum(1 for v in res["A_no_relay"][s]["fiedler_values"]     if v == 0.0) for s in SEEDS], dtype=float)
dur_b  = np.array([sum(1 for v in res["B_reactive"][s]["fiedler_values"]     if v == 0.0) for s in SEEDS], dtype=float)
dur_c  = np.array([sum(1 for v in res["C_anticipatory"][s]["fiedler_values"] if v == 0.0) for s in SEEDS], dtype=float)

print(f"\n{'='*72}")
print("  SUMMARY")
print(f"{'='*72}")
print(f"  Episode reduction vs no-relay:")
print(f"    B truly-reactive:   {np.mean(eps_a):.1f} → {np.mean(eps_b):.1f}  "
      f"(−{np.mean(eps_a) - np.mean(eps_b):.1f} ep/seed,  "
      f"{(np.mean(eps_a) - np.mean(eps_b)) / np.mean(eps_a) * 100:.0f}% reduction)")
print(f"    C anticipatory:     {np.mean(eps_a):.1f} → {np.mean(eps_c):.1f}  "
      f"(−{np.mean(eps_a) - np.mean(eps_c):.1f} ep/seed,  "
      f"{(np.mean(eps_a) - np.mean(eps_c)) / np.mean(eps_a) * 100:.0f}% reduction)")
print(f"\n  Duration reduction vs no-relay:")
print(f"    B truly-reactive:   {np.mean(dur_a):.1f} → {np.mean(dur_b):.1f}  "
      f"(−{np.mean(dur_a) - np.mean(dur_b):.1f} steps/seed,  "
      f"{(np.mean(dur_a) - np.mean(dur_b)) / np.mean(dur_a) * 100:.0f}% reduction)")
print(f"    C anticipatory:     {np.mean(dur_a):.1f} → {np.mean(dur_c):.1f}  "
      f"(−{np.mean(dur_a) - np.mean(dur_c):.1f} steps/seed,  "
      f"{(np.mean(dur_a) - np.mean(dur_c)) / np.mean(dur_a) * 100:.0f}% reduction)")
print(f"{'='*72}\n")
