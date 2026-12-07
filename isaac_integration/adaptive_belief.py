"""Reliability-aware particle belief for Isaac manipulation."""

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from planning.belief import ParticleBelief


class GraspAwareBelief(ParticleBelief):

    def predict(
        self,
        displacement,
        process_std=0.002,
        gripper_displacement=None,
        grasped=False,
        missing_steps=0,
        proprioception_weight=0.7,
        model_std=None,
        dt=0.5,
        gripper_opening=None
    ):

        model_motion = np.asarray(
            displacement,
            dtype=np.float64
        ).reshape(3)

        if not np.isfinite(model_motion).all():
            raise ValueError("Invalid model displacement")

        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid timestep")

        if not np.isfinite(process_std) or process_std < 0:
            raise ValueError("Invalid process noise")

        if not 0 <= proprioception_weight <= 1:
            raise ValueError("Invalid proprioception weight")

        missing_steps = max(0, int(missing_steps))

        fused_motion = model_motion.copy()

        disagreement = np.zeros(3, dtype=np.float64)

        proprioception_used = False

        adaptive_weight = 0.0

        grasp_reliability = 0.0

        opening_change = None

        # ====================================================
        # GRASP VALIDATION
        # ====================================================

        grasp_valid = bool(grasped)

        if gripper_opening is not None:

            gripper_opening = float(gripper_opening)

            grasp_valid = (
                grasp_valid
                and np.isfinite(gripper_opening)
                and 0.10 < gripper_opening < 0.95
            )

        previous_opening = getattr(
            self,
            "_previous_gripper_opening",
            None
        )

        # ====================================================
        # TIME-AWARE PROCESS NOISE
        # ====================================================

        time_scale = np.sqrt(dt / 0.5)

        base_std = process_std * time_scale

        effective_variance = np.full(
            3,
            base_std ** 2,
            dtype=np.float64
        )

        # ====================================================
        # RELIABILITY-DEPENDENT MOTION FUSION
        # ====================================================

        if grasp_valid and gripper_displacement is not None:

            gripper_motion = np.asarray(
                gripper_displacement,
                dtype=np.float64
            ).reshape(3)

            if not np.isfinite(gripper_motion).all():
                raise ValueError("Invalid gripper motion")

            disagreement = model_motion - gripper_motion

            if proprioception_weight == 1.0:

                # Preserve proprioception-only propagation
                # during scripted grasp acquisition.

                adaptive_weight = 1.0

                grasp_reliability = 1.0

            else:

                if (
                    previous_opening is not None
                    and gripper_opening is not None
                ):

                    opening_change = abs(
                        gripper_opening - previous_opening
                    )

                    # Opening stability is a proxy for
                    # grasp reliability, not proof of contact.

                    grasp_reliability = float(
                        np.exp(
                            -(opening_change / 0.02) ** 2
                        )
                    )

                else:

                    grasp_reliability = 0.0

                adaptive_weight = float(

                    proprioception_weight

                    + (
                        0.95 - proprioception_weight
                    ) * grasp_reliability
                )

            fused_motion = (

                (1.0 - adaptive_weight)
                * model_motion

                + adaptive_weight
                * gripper_motion
            )

            proprioception_used = True

            # ================================================
            # RELIABILITY-WEIGHTED UNCERTAINTY
            # ================================================

            # Retain a nonzero disagreement penalty even
            # when the presumed grasp is stable.

            disagreement_weight = max(

                0.25,

                0.5 * (
                    1.0 - 0.5 * grasp_reliability
                )
            )

            motion_std = (

                disagreement_weight

                * np.abs(disagreement)
            )

            effective_variance += motion_std ** 2

        # ====================================================
        # OPTIONAL METRIC MODEL UNCERTAINTY
        # ====================================================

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

        # ====================================================
        # OCCLUSION-AWARE PROCESS UNCERTAINTY
        # ====================================================

        if proprioception_used:

            dropout_multiplier = (

                1.0

                + 0.1 * min(missing_steps, 5)
            )

            uncertainty_mode = "reliability_aware"

        else:

            dropout_multiplier = (

                1.0

                + 0.1 * missing_steps
            )

            uncertainty_mode = "unconstrained"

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

        self.particles += fused_motion + noise

        if (
            gripper_opening is not None
            and np.isfinite(gripper_opening)
        ):

            self._previous_gripper_opening = (
                gripper_opening
            )

        # ====================================================
        # DIAGNOSTICS
        # ====================================================

        self.last_prediction = {

            "model_motion":
                model_motion.tolist(),

            "fused_motion":
                fused_motion.tolist(),

            "motion_disagreement":
                disagreement.tolist(),

            "motion_disagreement_norm":
                float(np.linalg.norm(disagreement)),

            "effective_process_std":
                effective_std.tolist(),

            "missing_steps":
                missing_steps,

            "dropout_multiplier":
                dropout_multiplier,

            "proprioception_used":
                proprioception_used,

            "proprioception_weight":
                adaptive_weight,

            "grasp_valid":
                grasp_valid,

            "grasp_reliability":
                grasp_reliability,

            "gripper_opening_change":
                opening_change,

            "uncertainty_mode":
                uncertainty_mode,

            "dt":
                float(dt),

            "time_scale":
                float(time_scale)
        }