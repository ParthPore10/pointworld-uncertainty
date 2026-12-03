"""Adaptive particle-based object belief estimation."""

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

        self.last_prediction = {}

        self.last_update = {}

    # ========================================================
    # BELIEF PREDICTION
    # ========================================================

    def predict(
        self,
        displacement,
        process_std=0.005,
        gripper_displacement=None,
        grasped=False,
        missing_steps=0,
        proprioception_weight=0.7,
        model_std=None
    ):
        """
        Propagate particles using world-model motion and
        optional proprioceptive information.

        All distances are expressed in meters.
        """

        model_motion = np.asarray(
            displacement,
            dtype=np.float64
        ).reshape(3)

        if not np.isfinite(model_motion).all():
            raise ValueError("Invalid model displacement")

        if not np.isfinite(process_std) or process_std < 0:
            raise ValueError("Invalid process standard deviation")

        if not 0 <= proprioception_weight <= 1:
            raise ValueError("Invalid proprioception weight")

        fused_motion = model_motion.copy()

        motion_disagreement = np.zeros(
            3,
            dtype=np.float64
        )

        proprioception_used = False

        # ====================================================
        # PROPRIOCEPTIVE MOTION FUSION
        # ====================================================

        if grasped and gripper_displacement is not None:

            gripper_motion = np.asarray(
                gripper_displacement,
                dtype=np.float64
            ).reshape(3)

            if np.isfinite(gripper_motion).all():

                motion_disagreement = (
                    model_motion - gripper_motion
                )

                fused_motion = (
                    (1.0 - proprioception_weight)
                    * model_motion
                    + proprioception_weight
                    * gripper_motion
                )

                proprioception_used = True

        # ====================================================
        # ADAPTIVE PROCESS UNCERTAINTY
        # ====================================================

        effective_variance = np.full(
            3,
            process_std ** 2,
            dtype=np.float64
        )

        # Increase uncertainty when motion predictions
        # disagree with measured gripper motion.

        if proprioception_used:

            effective_variance += (
                0.5 * motion_disagreement
            ) ** 2

        # Optional PointWorld predictive uncertainty.
        # Must be provided as metric displacement std.

        if model_std is not None:

            model_std = np.broadcast_to(
                np.asarray(
                    model_std,
                    dtype=np.float64
                ),
                (3,)
            )

            if (
                not np.isfinite(model_std).all()
                or np.any(model_std < 0)
            ):

                raise ValueError(
                    "Invalid model uncertainty"
                )

            effective_variance += model_std ** 2

        # Gradually increase process uncertainty
        # during consecutive missing observations.

        missing_steps = max(
            0,
            int(missing_steps)
        )

        dropout_multiplier = (
            1.0 + 0.1 * missing_steps
        )

        effective_std = (
            np.sqrt(effective_variance)
            * dropout_multiplier
        )

        # ====================================================
        # PARTICLE PROPAGATION
        # ====================================================

        noise = self.rng.normal(
            loc=0.0,
            scale=effective_std,
            size=self.particles.shape
        )

        self.particles += (
            fused_motion + noise
        )

        self.last_prediction = {

            "model_motion":
                model_motion.tolist(),

            "fused_motion":
                fused_motion.tolist(),

            "motion_disagreement":
                motion_disagreement.tolist(),

            "motion_disagreement_norm":
                float(
                    np.linalg.norm(
                        motion_disagreement
                    )
                ),

            "effective_process_std":
                effective_std.tolist(),

            "missing_steps":
                missing_steps,

            "dropout_multiplier":
                dropout_multiplier,

            "proprioception_used":
                proprioception_used,

            "proprioception_weight":
                proprioception_weight
                if proprioception_used
                else 0.0
        }

    # ========================================================
    # MEASUREMENT UPDATE
    # ========================================================

    def update(
        self,
        observation,
        observation_std=0.005,
        recovering=False,
        innovation_threshold=3.0,
        recovery_fraction=0.25
    ):
        """
        Bayesian measurement correction with optional
        particle recovery after observation dropout.
        """

        if observation is None:

            return

        observation = np.asarray(
            observation,
            dtype=np.float64
        ).reshape(3)

        if not np.isfinite(observation).all():

            raise ValueError(
                "Invalid observation"
            )

        if (
            not np.isfinite(observation_std)
            or observation_std <= 0
        ):

            raise ValueError(
                "Observation std must be positive"
            )

        if not 0 < recovery_fraction < 1:

            raise ValueError(
                "Invalid recovery fraction"
            )

        # ====================================================
        # MEASUREMENT INNOVATION
        # ====================================================

        innovation = (
            observation - self.mean
        )

        innovation_norm = float(
            np.linalg.norm(innovation)
        )

        innovation_covariance = (
            self.covariance
            + np.eye(3) * observation_std ** 2
        )

        normalized_innovation = float(
            np.sqrt(
                max(
                    0.0,
                    innovation
                    @ np.linalg.solve(
                        innovation_covariance,
                        innovation
                    )
                )
            )
        )

        recovery_used = False
        injected_particles = 0

        # ====================================================
        # PARTICLE RECOVERY
        # ====================================================

        # If observations return far away from the
        # predicted belief, the current particle population
        # may not adequately represent the true position.

        if (
            recovering
            and normalized_innovation
            > innovation_threshold
        ):

            self.resample()

            injected_particles = max(
                1,
                int(
                    self.num_particles
                    * recovery_fraction
                )
            )

            indices = self.rng.choice(
                self.num_particles,
                size=injected_particles,
                replace=False
            )

            self.particles[indices] = (
                self.rng.normal(
                    loc=observation,
                    scale=observation_std,
                    size=(injected_particles, 3)
                )
            )

            self.weights.fill(
                1.0 / self.num_particles
            )

            recovery_used = True

        # ====================================================
        # GAUSSIAN MEASUREMENT LIKELIHOOD
        # ====================================================

        residual = (
            self.particles - observation
        )

        squared_distance = np.sum(
            residual ** 2,
            axis=1
        )

        log_likelihood = (
            -0.5 * squared_distance
            / observation_std ** 2
        )

        log_weights = (
            np.log(
                np.maximum(
                    self.weights,
                    1e-300
                )
            )
            + log_likelihood
        )

        log_weights -= log_weights.max()

        weights = np.exp(log_weights)

        self.weights = (
            weights / weights.sum()
        )

        ess_before_resampling = (
            self.effective_sample_size()
        )

        # ====================================================
        # RESAMPLING
        # ====================================================

        if ess_before_resampling < (
            self.num_particles / 2
        ):

            self.resample()

        self.last_update = {

            "innovation":
                innovation.tolist(),

            "innovation_norm":
                innovation_norm,

            "normalized_innovation":
                normalized_innovation,

            "recovering":
                bool(recovering),

            "recovery_used":
                recovery_used,

            "injected_particles":
                injected_particles,

            "effective_sample_size":
                float(
                    ess_before_resampling
                ),

            "posterior_uncertainty":
                self.uncertainty
        }

    # ========================================================
    # SYSTEMATIC RESAMPLING
    # ========================================================

    def resample(self):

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

        # Rejuvenation prevents exact particle duplication.

        self.particles += self.rng.normal(
            loc=0.0,
            scale=0.002,
            size=self.particles.shape
        )

        self.weights.fill(
            1.0 / self.num_particles
        )

    # ========================================================
    # BELIEF STATISTICS
    # ========================================================

    def effective_sample_size(self):

        return float(
            1.0 / np.sum(
                self.weights ** 2
            )
        )

    @property
    def mean(self):

        return np.average(
            self.particles,
            axis=0,
            weights=self.weights
        )

    @property
    def covariance(self):

        centered = (
            self.particles - self.mean
        )

        return (
            centered.T
            @ (
                centered
                * self.weights[:, None]
            )
        )

    @property
    def uncertainty(self):

        return float(
            np.sqrt(
                max(
                    0.0,
                    np.trace(
                        self.covariance
                    )
                )
            )
        )

    def expected_goal_distance(self, target):

        target = np.asarray(
            target,
            dtype=np.float64
        ).reshape(3)

        distances = np.linalg.norm(
            self.particles - target,
            axis=1
        )

        return float(
            np.sum(
                self.weights * distances
            )
        )