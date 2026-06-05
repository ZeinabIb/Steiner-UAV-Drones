"""
graph/connectivity.py
=====================
UAV proximity graph construction and algebraic connectivity monitoring.

The ConnectivityMonitor builds an undirected proximity graph G = (V, E) where
each vertex represents a UAV and edges connect pairs of UAVs whose Euclidean
distance is within the transmission range R.  The primary health metric is the
Fiedler value λ₂ (second-smallest eigenvalue of the graph Laplacian), also
known as the *algebraic connectivity*.

Key properties of λ₂
---------------------
* λ₂ > 0  ⟺  the graph is connected.
* Larger λ₂  ⟹  more robust connectivity (harder to disconnect by removing
  a small number of nodes/edges).
* λ₂ < 0.5 is used here as the near-partition threshold (see below).

Edge weights
------------
Edges carry ``weight=1`` (unit) for the Laplacian/Fiedler computation and a
separate ``dist`` attribute (Euclidean distance in metres) for plotting only.
Using unit weights ensures λ₂ is the true algebraic connectivity of the
topology graph (bounded by [0, n] for an n-node graph), not an artefact of
distance scaling.  With distance weights, λ₂ would be inflated ~70× and
could reach values ≫ n, making the threshold meaningless.

Near-partition threshold
------------------------
With unit weights, λ₂ for a connected 10-node graph lies in (0, 10].  In
practice (200×200 m arena, tx_range=100 m, Gauss-Markov mobility) the per-step
mean is ≈ 1.0 and the maximum ≈ 3–4.  By the Cheeger inequality, λ₂ < 0.5
implies edge-expansion h < 0.5, meaning the graph has a genuine bottleneck
cut – a principled near-partition condition.

Reference:
    Fiedler, M. (1973). Algebraic connectivity of graphs.
    Czechoslovak Mathematical Journal, 23(2), 298–305.
"""

from __future__ import annotations

import numpy as np
import networkx as nx
from scipy.linalg import eigh


# λ₂ < 0.5 → edge-expansion h < 0.5 (Cheeger), genuine bottleneck cut.
NEAR_PARTITION_THRESHOLD: float = 0.5


class ConnectivityMonitor:
    """
    Builds and analyses the UAV proximity graph at each simulation step.

    Parameters
    ----------
    tx_range : float
        Transmission range in metres.  An edge (u, v) is added whenever
        the Euclidean distance d(u, v) ≤ tx_range.
    near_partition_threshold : float
        Fiedler value below which a near-partition event is declared.
        Defaults to NEAR_PARTITION_THRESHOLD (0.05).
    """

    def __init__(
        self,
        tx_range: float = 150.0,
        near_partition_threshold: float = NEAR_PARTITION_THRESHOLD,
    ) -> None:
        self.tx_range = float(tx_range)
        self.threshold = float(near_partition_threshold)  # exposed as parameter

        # The most recently computed proximity graph and Fiedler value
        self.graph: nx.Graph = nx.Graph()
        self.fiedler_value: float = 0.0

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def build_graph(self, positions: np.ndarray) -> nx.Graph:
        """
        Construct the proximity graph from current drone positions.

        All pairwise distances are computed via a vectorised NumPy operation,
        which is O(n²) but fast in practice for the swarm sizes considered
        in UAV research (n ≤ a few hundred).

        Parameters
        ----------
        positions : ndarray, shape (n, 3)
            3-D Cartesian positions of the n drones.

        Returns
        -------
        nx.Graph
            Proximity graph with node attribute ``pos`` (the 3-D position
            vector), edge attribute ``weight=1`` (unit, used for Laplacian),
            and edge attribute ``dist`` (Euclidean distance in metres, for
            plotting only).
        """
        n = len(positions)
        G = nx.Graph()

        # Add nodes with their 3-D position stored as a node attribute
        for i in range(n):
            G.add_node(i, pos=positions[i])

        # Vectorised pairwise Euclidean distance matrix  (n × n)
        diff = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
        dist_matrix = np.linalg.norm(diff, axis=-1)

        # Unit-weight edges: weight=1 for the Laplacian; dist for plotting.
        for i in range(n):
            for j in range(i + 1, n):
                d = dist_matrix[i, j]
                if d <= self.tx_range:
                    G.add_edge(i, j, weight=1.0, dist=float(d))

        self.graph = G
        return G

    # ------------------------------------------------------------------
    # Algebraic connectivity (Fiedler value)
    # ------------------------------------------------------------------

    def fiedler(self, G: nx.Graph | None = None) -> float:
        """
        Compute the Fiedler value λ₂ of the graph Laplacian.

        If the graph is disconnected (λ₂ = 0 analytically), the method
        returns 0.0 immediately without invoking the eigensolver.

        Parameters
        ----------
        G : nx.Graph or None
            Graph to analyse.  If None, uses ``self.graph`` (the most
            recently built proximity graph).

        Returns
        -------
        float
            Fiedler value λ₂ ≥ 0.
        """
        if G is None:
            G = self.graph

        n = G.number_of_nodes()
        if n < 2:
            # Trivially connected (or empty); define λ₂ = ∞ for a singleton.
            self.fiedler_value = float("inf")
            return self.fiedler_value

        # Fast disconnectedness check (avoids expensive eigen-decomposition)
        if not nx.is_connected(G):
            self.fiedler_value = 0.0
            return 0.0

        # Build the graph Laplacian L = D − A
        # NetworkX returns a NumPy matrix; convert to plain ndarray.
        L = nx.laplacian_matrix(G).toarray().astype(float)

        # We only need the two smallest eigenvalues (0 and λ₂).
        # scipy.linalg.eigh guarantees real output for symmetric matrices and
        # returns eigenvalues in ascending order.
        eigenvalues, _ = eigh(L, subset_by_index=[0, 1])
        lambda2 = float(eigenvalues[1])

        # Guard against tiny negative values due to floating-point rounding
        self.fiedler_value = max(0.0, lambda2)
        return self.fiedler_value

    # ------------------------------------------------------------------
    # High-level analysis helpers
    # ------------------------------------------------------------------

    def is_near_partition(self) -> bool:
        """
        Return True if the most recently computed Fiedler value is below
        the near-partition threshold, indicating imminent network split risk.
        """
        return self.fiedler_value < self.threshold

    def connectivity_ratio(self) -> float:
        """
        Compute the connectivity ratio as the fraction of node pairs that
        are connected in the proximity graph (i.e., reachable from each other).

        This is 1.0 for a fully connected graph and 0.0 if every node is
        isolated.  It complements the Fiedler value by quantifying *how much*
        of the network is still reachable.

        Returns
        -------
        float in [0, 1]
        """
        G = self.graph
        n = G.number_of_nodes()
        if n < 2:
            return 1.0

        total_pairs = n * (n - 1) / 2
        connected_pairs = sum(
            len(c) * (len(c) - 1) / 2
            for c in nx.connected_components(G)
        )
        return float(connected_pairs / total_pairs)

    def largest_component_fraction(self) -> float:
        """
        Return the fraction of nodes in the largest connected component.

        A value of 1.0 means the network is fully connected.

        Returns
        -------
        float in [0, 1]
        """
        G = self.graph
        n = G.number_of_nodes()
        if n == 0:
            return 0.0
        largest = max(nx.connected_components(G), key=len)
        return len(largest) / n

    def update(self, positions: np.ndarray) -> dict:
        """
        Convenience method: rebuild the graph and recompute all metrics.

        Parameters
        ----------
        positions : ndarray, shape (n, 3)
            Current drone positions.

        Returns
        -------
        dict with keys:
            ``fiedler``         – Fiedler value λ₂
            ``connected``       – bool, True if the graph is connected
            ``near_partition``  – bool, True if λ₂ < threshold
            ``conn_ratio``      – pairwise connectivity ratio ∈ [0, 1]
            ``lcc_fraction``    – largest-component fraction ∈ [0, 1]
            ``n_edges``         – number of edges in the proximity graph
        """
        self.build_graph(positions)
        lam2 = self.fiedler()
        return {
            "fiedler": lam2,
            "connected": nx.is_connected(self.graph),
            "near_partition": self.is_near_partition(),
            "conn_ratio": self.connectivity_ratio(),
            "lcc_fraction": self.largest_component_fraction(),
            "n_edges": self.graph.number_of_edges(),
        }
