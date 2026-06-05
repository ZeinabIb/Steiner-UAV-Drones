"""
count_episodes.py
=================
Report episode count and total duration for no-relay vs Steiner relay
over seeds 0-29, mean +/- 95% CI.

Episode: maximal contiguous run of timesteps where the realised lambda2 == 0.
Duration: total number of such steps (== near_partition_events already tracked).
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from steiner_uav.simulation.run_sim import run_simulation

SEEDS = range(30)
RELAY_SPEED = 8.0


def count_episodes(fiedler_values):
    """Count maximal contiguous runs of lam2 == 0."""
    episodes = 0
    in_episode = False
    for fv in fiedler_values:
        if fv == 0.0:
            if not in_episode:
                episodes += 1
                in_episode = True
        else:
            in_episode = False
    return episodes


def ci95(arr):
    return 1.96 * float(np.std(arr, ddof=1)) / np.sqrt(len(arr))


def run_condition(relay_enabled, label):
    episodes = []
    durations = []
    for seed in SEEDS:
        r = run_simulation(relay_enabled=relay_enabled, seed=seed,
                           verbose=False, relay_speed=RELAY_SPEED)
        fv = r["fiedler_values"]
        ep = count_episodes(fv)
        dur = int(sum(1 for v in fv if v == 0.0))
        episodes.append(ep)
        durations.append(dur)
        print(f"  [{label}] seed {seed:3d}: episodes={ep:3d}  duration={dur:4d}")
    return np.array(episodes), np.array(durations)


print(f"\n{'='*60}")
print(f"  EPISODE ANALYSIS  (seeds 0-29, relay_speed={RELAY_SPEED} m/s)")
print(f"{'='*60}")

print("\n[1/2] NO-RELAY ...")
ep_base, dur_base = run_condition(relay_enabled=False, label="no-relay")

print("\n[2/2] STEINER RELAY ...")
ep_relay, dur_relay = run_condition(relay_enabled=True, label="relay  ")

print(f"\n{'='*60}")
print(f"  RESULTS (mean +/- 95% CI, n=30)")
print(f"{'='*60}")
print(f"  {'Metric':<22}  {'No Relay':>18}  {'Steiner Relay':>18}")
print(f"  {'-'*58}")
print(f"  {'(a) Episode count':<22}  "
      f"{np.mean(ep_base):>7.1f} +/- {ci95(ep_base):>5.1f}  "
      f"  {np.mean(ep_relay):>7.1f} +/- {ci95(ep_relay):>5.1f}")
print(f"  {'(b) Total duration':<22}  "
      f"{np.mean(dur_base):>7.1f} +/- {ci95(dur_base):>5.1f}  "
      f"  {np.mean(dur_relay):>7.1f} +/- {ci95(dur_relay):>5.1f}")
print(f"{'='*60}")

ep_reduced  = np.mean(ep_relay)  < np.mean(ep_base)
dur_reduced = np.mean(dur_relay) < np.mean(dur_base)

if ep_reduced and dur_reduced:
    verdict = "The relay reduces both episode count and duration."
elif ep_reduced:
    verdict = "The relay reduces episode count but not duration."
elif dur_reduced:
    verdict = "The relay reduces duration but not episode count."
else:
    verdict = "The relay reduces neither episode count nor duration."

print(f"\n  {verdict}")
print()
