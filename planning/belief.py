"""Particle-based object belief estimation."""

import numpy as np


class ParticleBelief:

    def __init__(
        self,
        initial_position,
        num_particles=128,
        initial_std=0.005,
        seed=42
    ):

        self.num_particles = num_particles

        self.rng = np.random.default_rng(seed)

        initial_position = np.asarray(
            initial_position,
            dtype=np.float64
        ).reshape(3)

        self.particles = self.rng.normal(
            loc=initial_position,
            scale=initial_std,
            size=(num_particles, 3)
        )

        self.weights = np.full(
            num_particles,
            1.0 / num_particles
        )

    def predict(
        self,
        displacement,
        process_std=0.005
    ):
        """Propagate belief using predicted object motion."""

        displacement = np.asarray(
            displacement,
            dtype=np.float64
        ).reshape(3)

        noise = self.rng.normal(
            loc=0.0,
            scale=process_std,
            size=self.particles.shape
        )

        self.particles += displacement + noise

    def update(
        self,
        observation,
        observation_std=0.005
    ):
        """Correct belief using an observed object position."""

        # Missing observation due to occlusion.
        if observation is None:
            return

        observation = np.asarray(
            observation,
            dtype=np.float64
        ).reshape(3)

        if observation_std <= 0:
            raise ValueError(
                "Observation std must be positive"
            )

        residual = (
            self.particles - observation
        )

        squared_distance = np.sum(
            residual ** 2,
            axis=1
        )

        # Gaussian observation likelihood.
        log_likelihood = (
            -0.5 * squared_distance
            / observation_std ** 2
        )

        # Numerically stable Bayesian update.
        log_weights = (
            np.log(
                np.maximum(self.weights, 1e-300)
            )
            + log_likelihood
        )

        log_weights -= log_weights.max()

        weights = np.exp(log_weights)

        self.weights = weights / weights.sum()

        # Resample when particle degeneracy occurs.
        if self.effective_sample_size() < (
            self.num_particles / 2
        ):

            self.resample()

    def resample(self):
        """Systematic particle resampling."""

        positions = (
            self.rng.random()
            + np.arange(self.num_particles)
        ) / self.num_particles

        cumulative = np.cumsum(
            self.weights
        )

        cumulative[-1] = 1.0

        indices = np.searchsorted(
            cumulative,
            positions
        )

        self.particles = (
            self.particles[indices].copy()
        )

        # Particle rejuvenation to prevent collapse.
        self.particles += self.rng.normal(
            loc=0.0,
            scale=0.002,
            size=self.particles.shape
        )

        self.weights.fill(
            1.0 / self.num_particles
        )

    def effective_sample_size(self):

        return 1.0 / np.sum(
            self.weights ** 2
        )

    @property
    def mean(self):
        """Expected object position."""

        return np.average(
            self.particles,
            axis=0,
            weights=self.weights
        )

    @property
    def covariance(self):
        """Weighted position covariance."""

        centered = (
            self.particles - self.mean
        )

        return (
            centered.T
            @ (centered * self.weights[:, None])
        )

    @property
    def uncertainty(self):
        """Root mean squared positional spread in meters."""

        return float(
            np.sqrt(
                np.trace(self.covariance)
            )
        )

    def expected_goal_distance(self, target):
        """Expected distance to a target over the belief."""

        target = np.asarray(
            target,
            dtype=np.float64
        ).reshape(3)

        distances = np.linalg.norm(
            self.particles - target,
            axis=1
        )

        return float(
            np.sum(self.weights * distances)
        )