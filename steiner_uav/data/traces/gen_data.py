import numpy as np, networkx as nx, pandas as pd
from steiner_uav.mobility.gauss_markov import GaussMarkovMobility
from steiner_uav.graph.connectivity import ConnectivityMonitor

TX, N, STEPS = 100.0, 10, 300

def mst_max_edge(pos):
    # critical link: max edge of MST over complete graph = min bottleneck to span all nodes.
    # <= TX  <=> proximity graph connected;  > TX <=> disconnected (a real gap exists)
    G = nx.Graph()
    n = len(pos)
    for i in range(n):
        for j in range(i+1, n):
            G.add_edge(i, j, weight=float(np.linalg.norm(pos[i]-pos[j])))
    T = nx.minimum_spanning_tree(G)
    return max(d["weight"] for *_, d in T.edges(data=True))

rows = []
for seed in range(30):
    mob = GaussMarkovMobility(n_drones=N, alpha=0.85, mean_speed=4.0, sigma=2.0,
                              area_size=(200,200,50), dt=1.0, seed=seed)
    mon = ConnectivityMonitor(tx_range=TX)
    series = []
    for t in range(STEPS):
        pos = mob.step()
        m = mon.update(pos)
        lcrit = mst_max_edge(pos)
        series.append(dict(seed=seed, t=t, lcrit=lcrit, lam2=m["fiedler"],
                           connected=int(m["connected"]),
                           mean_dist=float(np.mean([np.linalg.norm(pos[i]-pos[j])
                                       for i in range(N) for j in range(i+1,N)]))))
    # derived: closing rate, and forward time-to-next-break (onset = lcrit crosses TX upward)
    onsets = [s["t"] for k,s in enumerate(series)
              if s["lcrit"]>TX and (k==0 or series[k-1]["lcrit"]<=TX)]
    for k,s in enumerate(series):
        s["dlcrit"] = 0.0 if k==0 else s["lcrit"]-series[k-1]["lcrit"]
        future = [o for o in onsets if o> s["t"]]
        s["t_break"] = (future[0]-s["t"]) if future else np.nan
        rows.append(s)

df = pd.DataFrame(rows)
df.to_parquet("data/trajectories.parquet")
print(f"Wrote data/trajectories.parquet : {len(df)} rows, {df['seed'].nunique()} seeds")
print(f"  connected steps: {(df.connected==1).sum()}   disconnected: {(df.connected==0).sum()}")
print(f"  break onsets total: {df.t_break.eq(0).sum() if 0 in df.t_break.values else 'see episodes'}")

# ---- learnability check: predict 'break within 5 steps' from leading features, on CONNECTED steps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
H = 5
d = df[df.connected==1].copy()
d["y"] = ((d.t_break>=0) & (d.t_break<=H)).astype(int)
train = d[d.seed<20]; test = d[d.seed>=20]
feats = ["lcrit","dlcrit","lam2","mean_dist"]
print(f"\nLearnability: predict disconnection within H={H} steps (connected steps only)")
print(f"  base rate (test): {test.y.mean()*100:.1f}% positive")
# single-feature AUCs
for f in feats:
    print(f"  AUC, {f:>9} alone : {roc_auc_score(test.y, test[f]):.3f}")
clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(train[feats], train.y)
print(f"  AUC, logistic(all 4) : {roc_auc_score(test.y, clf.predict_proba(test[feats])[:,1]):.3f}")
