"""
bc_wilcoxon.py
==============
Paired Wilcoxon signed-rank test: B vs C, connected init, seeds 0-29.
Three metrics: episode count, total duration, relay travel.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from scipy.stats import wilcoxon
from steiner_uav.simulation.run_sim import run_simulation

SEEDS = list(range(30))

def episodes(fv):
    count, in_ep = 0, False
    for v in fv:
        if v == 0.0:
            if not in_ep: count += 1; in_ep = True
        else: in_ep = False
    return count

print("Running B and C, connected init, 30 seeds ...")
RB, RC = {}, {}
for s in SEEDS:
    RB[s] = run_simulation(seed=s, verbose=False, relay_speed=8.0,
                           relay_enabled=True, relay_trigger="disconnected",
                           target_heuristic="mst", init_connected=True)
    RC[s] = run_simulation(seed=s, verbose=False, relay_speed=8.0,
                           relay_enabled=True, relay_trigger="near_partition",
                           target_heuristic="longest_link", init_connected=True)

ep_B  = np.array([episodes(RB[s]["fiedler_values"])        for s in SEEDS], float)
ep_C  = np.array([episodes(RC[s]["fiedler_values"])        for s in SEEDS], float)
dur_B = np.array([RB[s]["near_partition_events"]           for s in SEEDS], float)
dur_C = np.array([RC[s]["near_partition_events"]           for s in SEEDS], float)
trv_B = np.array([RB[s]["relay_distances"][-1]             for s in SEEDS], float)
trv_C = np.array([RC[s]["relay_distances"][-1]             for s in SEEDS], float)

SEP = "=" * 68

# ── Wilcoxon tests ─────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("  PAIRED WILCOXON SIGNED-RANK  B vs C  (connected init, n=30)")
print(f"  H0: no difference; alternative: two-sided")
print(f"{SEP}")
print(f"  {'Metric':<18}  {'mean B':>9}  {'mean C':>9}  {'mean C-B':>10}  {'W':>7}  {'p':>12}")
print(f"  {'-'*64}")

for name, arr_B, arr_C in [
    ("episodes",   ep_B,  ep_C),
    ("duration",   dur_B, dur_C),
    ("travel (m)", trv_B, trv_C),
]:
    diff = arr_C - arr_B
    # wilcoxon requires not all-zero diffs
    if np.all(diff == 0):
        print(f"  {name:<18}  {np.mean(arr_B):>9.4f}  {np.mean(arr_C):>9.4f}"
              f"  {np.mean(diff):>10.4f}  {'—':>7}  {'all ties':>12}")
    else:
        W, p = wilcoxon(diff, alternative="two-sided")
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        print(f"  {name:<18}  {np.mean(arr_B):>9.4f}  {np.mean(arr_C):>9.4f}"
              f"  {np.mean(diff):>10.4f}  {W:>7.1f}  {p:>12.6e}  {sig}")

print(f"{SEP}")

# ── Per-seed sign breakdown for episodes ───────────────────────────────────────
n_less = int(np.sum(ep_C < ep_B))   # C < B  (C better)
n_more = int(np.sum(ep_C > ep_B))   # C > B  (C worse)
n_tie  = int(np.sum(ep_C == ep_B))  # C == B

print(f"\n{SEP}")
print("  PER-SEED EPISODE SIGN BREAKDOWN  (C vs B, connected init)")
print(f"{SEP}")
print(f"  C < B (C better):  {n_less:>2}/30 = {n_less/30*100:.1f}%")
print(f"  C > B (C worse):   {n_more:>2}/30 = {n_more/30*100:.1f}%")
print(f"  C = B (tied):      {n_tie:>2}/30 = {n_tie/30*100:.1f}%")
print(f"\n  Per-seed detail (seed | B_ep | C_ep | sign):")
print(f"  {'seed':>5}  {'B_ep':>5}  {'C_ep':>5}  {'sign':>8}")
print(f"  {'-'*28}")
for s in SEEDS:
    b, c = int(ep_B[s]), int(ep_C[s])
    sign = "C<B" if c < b else ("C>B" if c > b else "tie")
    print(f"  {s:>5}  {b:>5}  {c:>5}  {sign:>8}")
print(f"{SEP}")

# ── Plain-language verdict ─────────────────────────────────────────────────────
diff_ep  = ep_C  - ep_B
diff_trv = trv_C - trv_B
W_ep,  p_ep  = wilcoxon(diff_ep,  alternative="two-sided") if not np.all(diff_ep==0)  else (float('nan'), 1.0)
W_trv, p_trv = wilcoxon(diff_trv, alternative="two-sided") if not np.all(diff_trv==0) else (float('nan'), 1.0)

print(f"\n  VERDICT")
print(f"  Episodes: W={W_ep:.1f}, p={p_ep:.4e} -- "
      + ("B and C do NOT differ significantly (p>=0.05)." if p_ep >= 0.05
         else f"B and C DIFFER significantly (p<0.05); C has {abs(float(np.mean(diff_ep))):.4f} fewer episodes on average."))
print(f"  Travel:   W={W_trv:.1f}, p={p_trv:.4e} -- "
      + ("B and C do NOT differ significantly (p>=0.05)." if p_trv >= 0.05
         else f"B and C DIFFER significantly (p<0.05); C travels {abs(float(np.mean(diff_trv))):.1f} m more on average."))
print()
