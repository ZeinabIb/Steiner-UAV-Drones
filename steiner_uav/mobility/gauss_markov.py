"""
mobility/gauss_markov.py
========================
3D Gauss-Markov mobility model for UAV swarm simulation.

The Gauss-Markov model is a first-order auto-regressive stochastic process
that introduces temporal correlation (memory) into random waypoint-like
movement.  It is widely used in UAV and MANET research because it avoids
the abrupt velocity changes of the pure random-walk model while remaining
analytically tractable.

Model equations (per axis, discretised at dt = 1 s):
    v_x(t) = α · v_x(t-1) + (1-α) · μ_x + sqrt(1-α²) · σ · N(0,1)

where
    α  ∈ [0,1]  – memory factor  (0 → memoryless, 1 → constant velocity)
    μ_x         – long-run mean speed component on x-axis
    σ           – speed standard deviation

Boundary handling: elastic reflection (velocity component is negated when the
drone would leave the mission volume, and position is clamped to the boundary).

Reference:
    Liang & Haas, "Predictive Distance-Based Mobility Management for PCS
    Networks", IEEE/ACM ToN, 1999.
"""

import numpy as np


class GaussMarkovMobility:
    """
    3-D Gauss-Markov mobility model for a swarm of N UAV drones.

    Parameters
    ----------
    n_drones : int
        Number of UAV drones in the swarm.
    alpha : float
        Memory factor in [0, 1].  Higher values → smoother trajectories.
    mean_speed : float
        Long-run mean speed magnitude (m/s).
    sigma : float
        Standard deviation of the Gaussian perturbation added each step.
    area_size : tuple of (float, float, float)
        Bounding box dimensions (x_max, y_max, z_max) in metres.
    dt : float
        Simulation time step in seconds (default 1 s).
    seed : int or None
        Random seed for reproducibility.
    """

    def __init__(
        self,
        n_drones: int,
        alpha: float = 0.75,
        mean_speed: float = 5.0,
        sigma: float = 2.0,
        area_size: tuple = (500.0, 500.0, 100.0),
        dt: float = 1.0,
        seed: int | None = 42,
    ) -> None:
        self.n = n_drones
        self.alpha = float(alpha)
        self.mean_speed = float(mean_speed)
        self.sigma = float(sigma)
        self.area = np.array(area_size, dtype=float)  # (x_max, y_max, z_max)
        self.dt = float(dt)
        self.rng = np.random.default_rng(seed)

        # ── Initial positions: uniformly distributed inside the mission volume ──
        self.positions = self.rng.uniform(
            low=0.0, high=self.area, size=(self.n, 3)
        )

        # ── Initial velocities: random direction, magnitude ≈ mean_speed ──
        angles = self.rng.uniform(0.0, 2 * np.pi, size=(self.n,))
        elevs = self.rng.uniform(-np.pi / 6, np.pi / 6, size=(self.n,))
        self.velocities = np.column_stack(
            [
                self.mean_speed * np.cos(elevs) * np.cos(angles),
                self.mean_speed * np.cos(elevs) * np.sin(angles),
                self.mean_speed * np.sin(elevs),
            ]
        )

        # Long-run mean velocity components (isotropic; zero net drift)
        self._mu = np.zeros((self.n, 3))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def step(self) -> np.ndarray:
        """
        Advance all drones by one time step.

        Applies the Gauss-Markov velocity update and integrates positions.
        Boundary reflections are applied component-wise so trajectories stay
        inside the mission volume.

        Returns
        -------
        positions : ndarray, shape (n_drones, 3)
            Updated 3-D positions after this step.
        """
        noise = self.rng.standard_normal(size=(self.n, 3))

        # Gauss-Markov velocity update (vectorised over all drones and axes)
        self.velocities = (
            self.alpha * self.velocities
            + (1.0 - self.alpha) * self._mu
            + np.sqrt(1.0 - self.alpha ** 2) * self.sigma * noise
        )

        # Integrate positions
        self.positions += self.velocities * self.dt

        # ── Elastic boundary reflection ──
        for axis in range(3):
            lo, hi = 0.0, self.area[axis]

            # Reflect drones that have crossed the lower boundary
            mask_lo = self.positions[:, axis] < lo
            self.positions[mask_lo, axis] = -self.positions[mask_lo, axis]
            self.velocities[mask_lo, axis] *= -1.0

            # Reflect drones that have crossed the upper boundary
            mask_hi = self.positions[:, axis] > hi
            self.positions[mask_hi, axis] = (
                2.0 * hi - self.positions[mask_hi, axis]
            )
            self.velocities[mask_hi, axis] *= -1.0

            # Hard clamp to handle edge cases (double reflections, etc.)
            self.positions[:, axis] = np.clip(
                self.positions[:, axis], lo, hi
            )

        return self.positions.copy()

    def get_positions(self) -> np.ndarray:
        """
        Return the current drone positions without advancing the simulation.

        Returns
        -------
        ndarray, shape (n_drones, 3)
        """
        return self.positions.copy()

    def reset(self, seed: int | None = None) -> np.ndarray:
        """
        Re-initialise all drone positions and velocities.

        Parameters
        ----------
        seed : int or None
            If provided, re-seeds the internal RNG before re-initialisation.

        Returns
        -------
        ndarray, shape (n_drones, 3)  – initial positions after reset.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.positions = self.rng.uniform(
            low=0.0, high=self.area, size=(self.n, 3)
        )
        angles = self.rng.uniform(0.0, 2 * np.pi, size=(self.n,))
        elevs = self.rng.uniform(-np.pi / 6, np.pi / 6, size=(self.n,))
        self.velocities = np.column_stack(
            [
                self.mean_speed * np.cos(elevs) * np.cos(angles),
                self.mean_speed * np.cos(elevs) * np.sin(angles),
                self.mean_speed * np.sin(elevs),
            ]
        )
        return self.positions.copy()
