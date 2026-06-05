"""
steiner/mst_heuristic.py
========================
MST-based Steiner relay placement heuristic for UAV network connectivity.

Algorithm overview
------------------
The Steiner tree problem asks for the minimum-weight tree spanning a given
terminal set *S* inside a metric space, where non-terminal *Steiner points*
(relay drones) may be added to reduce total edge length.  The general problem
is NP-hard, so we use a well-known 2-approximation heuristic:

1. **Build the metric closure** on the terminal set S (mission drones) using
   shortest-path distances in the full graph.
2. **Compute the MST** of this metric closure (Kruskal / Prim).
3. **Subdivide long edges**: any edge in the MST whose length exceeds the
   transmission range R is split into ⌈d/R⌉ − 1 equally-spaced relay points.
4. **Greedy merge**: relay points that are within R of each other are merged
   into their centroid to further reduce relay count.

The output is a list of 3-D positions for relay drones that, when placed at
those coordinates, restore full connectivity of the mission-drone network.

References
----------
* Robins & Zelikovsky (2005). "Tighter Bounds for Graph Steiner Tree
  Approximation." SIAM J. Discrete Math.
* Cheng et al. (2013). "Relay node placement in wireless sensor networks."
  IEEE Trans. Computers.
"""

from __future__ import annotations

import numpy as np
import networkx as nx
from itertools import combinations


class SteinerMSTHeuristic:
    """
    MST-subdivision heuristic for minimum Steiner relay placement.

    Parameters
    ----------
    tx_range : float
        Transmission range of each drone in metres.  Edges longer than this
        value will be subdivided with relay points.
    merge_radius : float or None
        Maximum distance between two relay points for them to be merged into
        their centroid.  If None, defaults to ``tx_range / 2``.
    """

    def __init__(
        self,
        tx_range: float = 150.0,
        merge_radius: float | None = None,
    ) -> None:
        self.tx_range = float(tx_range)
        self.merge_radius = (
            float(merge_radius) if merge_radius is not None else self.tx_range / 2.0
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def relay_positions(self, positions: np.ndarray) -> np.ndarray:
        """
        Compute the minimum set of relay positions needed to maintain
        full connectivity for the given terminal (mission drone) positions.

        Parameters
        ----------
        positions : ndarray, shape (n, 3)
            3-D positions of the n mission drones (terminals).

        Returns
        -------
        relays : ndarray, shape (k, 3)
            Positions of the k Steiner relay drones.  Returns an empty array
            if no relays are needed (all drones already within range of each
            other via the MST).
        """
        n = len(positions)
        if n < 2:
            return np.empty((0, 3), dtype=float)

        # ── Step 1: Build complete weighted graph on terminals ──────────
        # Edge weight = Euclidean distance between terminal pairs.
        G_complete = self._build_complete_graph(positions)

        # ── Step 2: MST of the terminal complete graph ──────────────────
        mst_edges = list(nx.minimum_spanning_edges(G_complete, weight="weight", data=True))

        # ── Step 3: Subdivide edges longer than tx_range ────────────────
        relay_candidates: list[np.ndarray] = []
        for u, v, data in mst_edges:
            d = data["weight"]
            if d > self.tx_range:
                # Number of hops needed to cover this edge
                n_hops = int(np.ceil(d / self.tx_range))
                # Number of interior relay points = n_hops − 1
                n_relays = n_hops - 1
                p_u = positions[u]
                p_v = positions[v]
                for k in range(1, n_relays + 1):
                    # Linearly interpolate between p_u and p_v
                    t = k / n_hops
                    relay_pt = p_u + t * (p_v - p_u)
                    relay_candidates.append(relay_pt)

        if not relay_candidates:
            return np.empty((0, 3), dtype=float)

        relay_array = np.array(relay_candidates, dtype=float)

        # ── Step 4: Greedy merge of nearby relay points ─────────────────
        relay_array = self._greedy_merge(relay_array)

        return relay_array

    def relay_count(self, positions: np.ndarray) -> int:
        """
        Return the number of relay drones required for the given positions.

        Parameters
        ----------
        positions : ndarray, shape (n, 3)

        Returns
        -------
        int – number of Steiner relay drones needed.
        """
        return len(self.relay_positions(positions))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_complete_graph(self, positions: np.ndarray) -> nx.Graph:
        """
        Build a complete graph on the terminal set with Euclidean edge weights.

        Parameters
        ----------
        positions : ndarray, shape (n, 3)

        Returns
        -------
        nx.Graph – complete weighted graph on n terminals.
        """
        n = len(positions)
        G = nx.Graph()
        G.add_nodes_from(range(n))

        for i, j in combinations(range(n), 2):
            dist = float(np.linalg.norm(positions[i] - positions[j]))
            G.add_edge(i, j, weight=dist)

        return G

    def _greedy_merge(self, relays: np.ndarray) -> np.ndarray:
        """
        Iteratively merge pairs of relay points that are within
        ``self.merge_radius`` of each other into their centroid.

        The procedure repeats until no two relay points are close enough to
        merge, reducing the total relay count.

        Parameters
        ----------
        relays : ndarray, shape (k, 3)
            Initial relay point positions.

        Returns
        -------
        ndarray, shape (k', 3) with k' ≤ k – merged relay positions.
        """
        # Work with a list for easy deletion; convert back to ndarray at end.
        pts = list(relays)
        merged = True

        while merged and len(pts) > 1:
            merged = False
            new_pts: list[np.ndarray] = []
            used = [False] * len(pts)

            for i in range(len(pts)):
                if used[i]:
                    continue
                cluster = [pts[i]]
                used[i] = True
                for j in range(i + 1, len(pts)):
                    if used[j]:
                        continue
                    if np.linalg.norm(pts[i] - pts[j]) <= self.merge_radius:
                        cluster.append(pts[j])
                        used[j] = True
                        merged = True
                # Replace the cluster with its centroid
                centroid = np.mean(cluster, axis=0)
                new_pts.append(centroid)

            pts = new_pts

        if not pts:
            return np.empty((0, 3), dtype=float)
        return np.array(pts, dtype=float)


class BottleneckHeuristic:
    """
    Relay target heuristics for connected-but-weakly-connected mission graphs
    (0 < λ₂ < threshold).  SteinerMSTHeuristic is a no-op for connected graphs;
    these heuristics identify which current link is closest to failure and direct
    the relay to reinforce it before the partition occurs.

    Two variants
    ------------
    longest_link_target  – midpoint of the longest edge in the Euclidean MST.
                           For a connected proximity graph every MST edge is
                           ≤ tx_range; the longest is closest to the range
                           threshold and will break first.

    fiedler_cut_target   – compute the Fiedler eigenvector of the unit-weight
                           proximity Laplacian, partition nodes by sign, then
                           target the midpoint of the longest edge in the
                           proximity graph that crosses the spectral partition.
                           This is the algebraic bottleneck link.
    """

    def __init__(self, tx_range: float = 150.0) -> None:
        self.tx_range = float(tx_range)

    # ------------------------------------------------------------------

    def longest_link_target(self, positions: np.ndarray) -> np.ndarray | None:
        """
        Return the midpoint of the longest edge in the MST of the complete
        Euclidean graph on the mission drone positions.

        For a connected proximity graph this edge is guaranteed ≤ tx_range
        (proved via Kruskal monotonicity) and is the link most likely to
        exceed tx_range — and thereby disconnect the network — next.
        """
        n = len(positions)
        if n < 2:
            return None

        G = nx.Graph()
        G.add_nodes_from(range(n))
        for i, j in combinations(range(n), 2):
            d = float(np.linalg.norm(positions[i] - positions[j]))
            G.add_edge(i, j, weight=d)

        mst_edges = list(nx.minimum_spanning_edges(G, weight="weight", data=True))
        if not mst_edges:
            return None

        u, v, data = max(mst_edges, key=lambda e: e[2]["weight"])
        return (positions[u] + positions[v]) / 2.0

    # ------------------------------------------------------------------

    def fiedler_cut_target(self, positions: np.ndarray) -> np.ndarray | None:
        """
        Partition nodes by the sign of the Fiedler eigenvector of the
        unit-weight proximity-graph Laplacian.  Among the edges in the
        proximity graph that cross the resulting spectral partition, return
        the midpoint of the longest (closest to tx_range) — the spectral
        bottleneck link.

        Falls back to longest_link_target if the graph is not connected or
        the Fiedler vector has degenerate sign structure.
        """
        from scipy.linalg import eigh

        n = len(positions)
        if n < 2:
            return None

        # Pairwise Euclidean distances
        diff = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
        dist_matrix = np.linalg.norm(diff, axis=-1)

        # Unit-weight proximity graph
        G = nx.Graph()
        G.add_nodes_from(range(n))
        for i in range(n):
            for j in range(i + 1, n):
                if dist_matrix[i, j] <= self.tx_range:
                    G.add_edge(i, j, weight=1.0)

        if not nx.is_connected(G):
            return self.longest_link_target(positions)

        # Fiedler vector: second eigenvector of the unit-weight Laplacian
        L = nx.laplacian_matrix(G).toarray().astype(float)
        _, eigvecs = eigh(L, subset_by_index=[0, 1])
        fiedler_vec = eigvecs[:, 1]

        # Partition by sign
        pos_nodes = {i for i in range(n) if fiedler_vec[i] >= 0}
        neg_nodes = {i for i in range(n) if fiedler_vec[i] <  0}

        if not pos_nodes or not neg_nodes:
            return self.longest_link_target(positions)

        # Crossing edges in the proximity graph, ranked by Euclidean length
        crossing = [
            (i, j, dist_matrix[i, j])
            for i, j in G.edges()
            if (i in pos_nodes) != (j in pos_nodes)
        ]

        if not crossing:
            return self.longest_link_target(positions)

        u, v, _ = max(crossing, key=lambda e: e[2])
        return (positions[u] + positions[v]) / 2.0

