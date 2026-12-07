"""Grasp alignment and bounded recovery for PointWorld.

Extends the existing closed-loop manipulation controller.
The world model, particle belief and planners remain unchanged.

For simulation experiments only.
"""

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "zero_shots"))

from planning import closed_loop as base


OriginalStages = base.ManipulationStages

original_select_action_scale = base.select_action_scale


# ============================================================
# GRASP CONFIGURATION
# ============================================================

class GraspConfig:

    RIM_RADIUS = 0.050

    MIN_RADIAL_DISTANCE = 0.040
    MAX_RADIAL_DISTANCE = 0.060

    TARGET_VERTICAL_OFFSET = -0.005

    MIN_VERTICAL_OFFSET = -0.018
    MAX_VERTICAL_OFFSET = 0.005

    VERTICAL_TOLERANCE = 0.006
    RADIAL_TOLERANCE = 0.006

    OPEN_THRESHOLD = 0.70

    MIN_GRASP_STEPS = 4
    MAX_GRASP_STEPS = 15

    CLOSED_THRESHOLD = 0.10

    OPENING_TOLERANCE = 0.005

    STABLE_GRASP_STEPS = 2

    VERIFY_LIFT_STEPS = 3

    MIN_VERIFIED_RISE = 0.012

    MIN_LIFT_RATIO = 0.45
    MAX_LIFT_RATIO = 1.60

    MAX_RETRIES = 2

    MAX_APPROACH_STEPS = 60
    MAX_RECOVERY_STEPS = 20


# ============================================================
# IMPROVED MANIPULATION CONTROLLER
# ============================================================

class RobustManipulationStages(OriginalStages):

    def __init__(
        self,
        object_centroid,
        plate_centroid,
        object_points
    ):

        super().__init__(
            object_centroid=object_centroid,
            plate_centroid=plate_centroid,
            object_points=object_points
        )

        self.grasp_config = GraspConfig()

        self.grasp_retries = 0

        self.grasp_verified = False

        self.lift_reference_object = None

        self.lift_reference_gripper = None

        self.grasp_direction = None

        self.recovery_reference_z = None

        self.recovery_return_z = None

        self.previous_gripper_opening = None

        self.stable_grasp_steps = 0

        # Corrected action budgets.

        self.max_stage_steps.update({

            "APPROACH":
                self.grasp_config.MAX_APPROACH_STEPS,

            "GRASP":
                self.grasp_config.MAX_GRASP_STEPS + 1,

            "LIFT":
                25,

            "GRASP_RECOVERY":
                self.grasp_config.MAX_RECOVERY_STEPS
        })


    # ========================================================
    # GRASP TARGET ESTIMATION
    # ========================================================

    def get_grasp_target(
        self,
        gripper,
        rim_center
    ):

        cfg = self.grasp_config

        radial_vector = (
            gripper[:2] - rim_center[:2]
        )

        radial_distance = np.linalg.norm(
            radial_vector
        )

        if self.grasp_direction is None:

            if radial_distance > 0.001:

                self.grasp_direction = (
                    radial_vector / radial_distance
                )

            else:

                self.grasp_direction = np.array([
                    0.0,
                    -1.0
                ])

        target = rim_center.copy()

        target[:2] += (
            cfg.RIM_RADIUS
            * self.grasp_direction
        )

        target[2] += (
            cfg.TARGET_VERTICAL_OFFSET
        )

        return target


    # ========================================================
    # ALIGNMENT CHECK
    # ========================================================

    def check_alignment(
        self,
        gripper,
        rim_center,
        object_points
    ):

        cfg = self.grasp_config

        radial_distance = np.linalg.norm(
            gripper[:2] - rim_center[:2]
        )

        vertical_offset = float(
            gripper[2] - rim_center[2]
        )

        nearest_distance = float(
            np.linalg.norm(
                object_points - gripper,
                axis=1
            ).min()
        )

        radial_ok = (
            cfg.MIN_RADIAL_DISTANCE
            <= radial_distance
            <= cfg.MAX_RADIAL_DISTANCE
        )

        vertical_ok = (
            cfg.MIN_VERTICAL_OFFSET
            <= vertical_offset
            <= cfg.MAX_VERTICAL_OFFSET
        )

        surface_ok = (
            nearest_distance <= self.grasp_distance
        )

        print("\nGRASP ALIGNMENT")

        print(
            "Radial distance (mm):",
            radial_distance * 1000
        )

        print(
            "Vertical offset (mm):",
            vertical_offset * 1000
        )

        print(
            "Nearest surface distance (mm):",
            nearest_distance * 1000
        )

        print(
            "Radial alignment:",
            radial_ok
        )

        print(
            "Vertical alignment:",
            vertical_ok
        )

        print(
            "Surface proximity:",
            surface_ok
        )

        return (
            radial_ok
            and vertical_ok
            and surface_ok
        )


    # ========================================================
    # APPROACH CONTROLLER
    # ========================================================

    def select_approach(
        self,
        observation,
        object_points,
        observed_base,
        gripper,
        opening
    ):

        cfg = self.grasp_config

        rim_center = base.get_valid_bowl_rim(
            observation
        )

        if (
            rim_center is None
            or len(object_points) == 0
        ):

            return "hold", observed_base.copy()

        target = self.get_grasp_target(
            gripper,
            rim_center
        )

        aligned = self.check_alignment(
            gripper,
            rim_center,
            object_points
        )

        # Preserve already suitable initial grasps.

        if aligned:

            self.grasp_verified = False

            self.previous_gripper_opening = opening

            self.stable_grasp_steps = 0

            self.transition("GRASP")

            return "grasp", observed_base.copy()

        # Open before attempting repositioning.

        if opening < cfg.OPEN_THRESHOLD:

            return "release", observed_base.copy()

        radial_distance = np.linalg.norm(
            gripper[:2] - rim_center[:2]
        )

        vertical_error = (
            target[2] - gripper[2]
        )

        # Prioritize vertical correction when horizontal
        # alignment is already acceptable.

        if (
            cfg.MIN_RADIAL_DISTANCE
            <= radial_distance
            <= cfg.MAX_RADIAL_DISTANCE

            and abs(vertical_error)
                > cfg.VERTICAL_TOLERANCE
        ):

            action = (
                "up"
                if vertical_error > 0
                else "down"
            )

        else:

            action = base.direction_to_target(
                gripper,
                target
            )

        print(
            "Grasp target:",
            target
        )

        print(
            "Grasp alignment action:",
            action
        )

        return action, observed_base.copy()


    # ========================================================
    # FEEDBACK-BASED GRIPPER CLOSURE
    # ========================================================

    def select_grasp(
        self,
        observed_base,
        gripper,
        opening
    ):

        cfg = self.grasp_config

        opening_change = float("inf")

        if self.previous_gripper_opening is not None:

            opening_change = abs(
                opening - self.previous_gripper_opening
            )

        sufficiently_closed = (
            opening <= cfg.CLOSED_THRESHOLD
        )

        stable = (
            opening_change <= cfg.OPENING_TOLERANCE
        )

        if sufficiently_closed and stable:

            self.stable_grasp_steps += 1

        else:

            self.stable_grasp_steps = 0

        self.previous_gripper_opening = opening

        print("\nFEEDBACK-BASED GRASPING")

        print(
            "Grasp actions:",
            self.stage_steps
        )

        print(
            "Maximum grasp actions:",
            cfg.MAX_GRASP_STEPS
        )

        print(
            "Gripper opening:",
            opening
        )

        print(
            "Opening change:",
            opening_change
        )

        print(
            "Sufficiently closed:",
            sufficiently_closed
        )

        print(
            "Stable observations:",
            self.stable_grasp_steps
        )

        # Lift only after sufficient closure and stability.

        if (
            self.stage_steps >= cfg.MIN_GRASP_STEPS

            and sufficiently_closed

            and self.stable_grasp_steps
                >= cfg.STABLE_GRASP_STEPS
        ):

            print("GRIPPER CLOSURE VERIFIED")

            return self.start_verification(
                observed_base,
                gripper
            )

        # Recover if closure does not stabilize.

        if self.stage_steps >= cfg.MAX_GRASP_STEPS:

            self.lift_reference_object = (
                observed_base.copy()
            )

            self.lift_reference_gripper = (
                gripper.copy()
            )

            return self.start_recovery(
                observed_base=observed_base,
                gripper=gripper,
                reason=(
                    "Gripper closure did not stabilize"
                )
            )

        return "grasp", observed_base.copy()


    # ========================================================
    # START GRASP VERIFICATION
    # ========================================================

    def start_verification(
        self,
        observed_base,
        gripper
    ):

        self.lift_reference_object = (
            observed_base.copy()
        )

        self.lift_reference_gripper = (
            gripper.copy()
        )

        self.grasp_verified = False

        self.transition("LIFT")

        print("\nSTARTING GRASP VERIFICATION")

        goal = self.initial_object.copy()

        goal[2] = self.clearance_z

        return "up", goal


    # ========================================================
    # GRASP FAILURE RECOVERY
    # ========================================================

    def start_recovery(
        self,
        observed_base,
        gripper,
        reason
    ):

        cfg = self.grasp_config

        if self.grasp_retries >= cfg.MAX_RETRIES:

            self.fail(
                f"Grasp recovery exhausted: {reason}"
            )

            return None, None

        self.grasp_retries += 1

        self.grasp_verified = False

        self.grasp_direction = None

        self.previous_gripper_opening = None

        self.stable_grasp_steps = 0

        self.recovery_reference_z = float(
            observed_base[2]
        )

        self.recovery_return_z = float(
            self.lift_reference_gripper[2]
        )

        self.transition("GRASP_RECOVERY")

        print("\nGRASP RECOVERY")

        print(
            "Reason:",
            reason
        )

        print(
            "Retry:",
            self.grasp_retries,
            "/",
            cfg.MAX_RETRIES
        )

        # Return toward the original grasp height
        # before opening the gripper.

        return self.select_recovery(
            observed_base,
            gripper,
            opening=None
        )


    # ========================================================
    # RECOVERY CONTROLLER
    # ========================================================

    def select_recovery(
        self,
        observed_base,
        gripper,
        opening
    ):

        cfg = self.grasp_config

        if (
            gripper[2]
            > self.recovery_return_z + 0.006
        ):

            return "down", observed_base.copy()

        if (
            opening is None
            or opening < cfg.OPEN_THRESHOLD
        ):

            return "release", observed_base.copy()

        self.grasp_direction = None

        self.previous_gripper_opening = None

        self.stable_grasp_steps = 0

        self.transition("APPROACH")

        return "hold", observed_base.copy()


    # ========================================================
    # VERIFY OBJECT MOTION DURING LIFT
    # ========================================================

    def select_lift(
        self,
        observation,
        object_points,
        position_estimate,
        observed_base,
        gripper
    ):

        cfg = self.grasp_config

        if (
            self.lift_reference_object is None

            or self.lift_reference_gripper is None
        ):

            self.fail(
                "Missing grasp verification reference"
            )

            return None, None

        object_rise = float(
            observed_base[2]
            - self.lift_reference_object[2]
        )

        gripper_rise = float(
            gripper[2]
            - self.lift_reference_gripper[2]
        )

        lift_ratio = (

            object_rise / gripper_rise

            if gripper_rise > 0.005

            else 0.0
        )

        print("\nGRASP VERIFICATION")

        print(
            "Object elevation (mm):",
            object_rise * 1000
        )

        print(
            "Gripper elevation (mm):",
            gripper_rise * 1000
        )

        print(
            "Object-gripper lift ratio:",
            lift_ratio
        )

        if (
            self.stage_steps >= cfg.VERIFY_LIFT_STEPS

            and not self.grasp_verified
        ):

            verified = (

                object_rise >= cfg.MIN_VERIFIED_RISE

                and gripper_rise > 0.005

                and cfg.MIN_LIFT_RATIO
                    <= lift_ratio
                    <= cfg.MAX_LIFT_RATIO
            )

            if not verified:

                return self.start_recovery(
                    observed_base=observed_base,
                    gripper=gripper,
                    reason=(
                        "Object did not consistently "
                        "follow gripper during lift"
                    )
                )

            self.grasp_verified = True

            print("GRASP VERIFIED SUCCESSFULLY")

        # Detect substantial separation after verification.

        if (
            self.grasp_verified

            and gripper_rise > 0.025

            and (
                object_rise
                < 0.35 * gripper_rise
            )
        ):

            return self.start_recovery(
                observed_base=observed_base,
                gripper=gripper,
                reason="Possible grasp loss during lift"
            )

        goal = self.initial_object.copy()

        goal[2] = self.clearance_z

        if not self.grasp_verified:

            return "up", goal

        # Preserve the original transport transition.

        return super().select(
            observation,
            object_points,
            position_estimate
        )


    # ========================================================
    # UNIFIED STAGE SELECTION
    # ========================================================

    def select(
        self,
        observation,
        object_points,
        position_estimate
    ):

        if observation.get("task_success") is True:

            self.transition("SUCCESS")

            return None, None

        if self.stage in ("SUCCESS", "FAILED"):

            return None, None

        observed_base = base.get_valid_bowl_base(
            observation
        )

        # Do not perform grasping or recovery movements
        # without valid object observations.

        if (
            observed_base is None

            or len(object_points) == 0

            or observation.get("dropout_active", False)
        ):

            if self.stage == "GRASP":

                self.previous_gripper_opening = None

                self.stable_grasp_steps = 0

            return (
                "hold",
                self.current_goal(
                    position_estimate
                )
            )

        gripper = np.asarray(
            observation["gripper_position"],
            dtype=np.float64
        ).reshape(3)

        opening = float(
            observation["gripper_opening"]
        )

        if (
            not np.isfinite(gripper).all()

            or not np.isfinite(opening)
        ):

            if self.stage == "GRASP":

                self.previous_gripper_opening = None

                self.stable_grasp_steps = 0

            return (
                "hold",
                self.current_goal(
                    position_estimate
                )
            )

        # ====================================================
        # APPROACH
        # ====================================================

        if self.stage == "APPROACH":

            return self.select_approach(
                observation=observation,
                object_points=object_points,
                observed_base=observed_base,
                gripper=gripper,
                opening=opening
            )

        # ====================================================
        # GRASP
        # ====================================================

        if self.stage == "GRASP":

            return self.select_grasp(
                observed_base=observed_base,
                gripper=gripper,
                opening=opening
            )

        # ====================================================
        # RECOVERY
        # ====================================================

        if self.stage == "GRASP_RECOVERY":

            return self.select_recovery(
                observed_base=observed_base,
                gripper=gripper,
                opening=opening
            )

        # ====================================================
        # LIFT
        # ====================================================

        if self.stage == "LIFT":

            return self.select_lift(
                observation=observation,
                object_points=object_points,
                position_estimate=position_estimate,
                observed_base=observed_base,
                gripper=gripper
            )

        # Preserve original transport, lowering and release.

        return super().select(
            observation,
            object_points,
            position_estimate
        )


# ============================================================
# APPROACH AND RECOVERY ACTION SCALING
# ============================================================

def select_action_scale(
    stage,
    position_estimate,
    goal_world
):

    if stage == "APPROACH":

        return base.FINE_SCALE

    if stage == "GRASP_RECOVERY":

        return base.FINE_SCALE

    return original_select_action_scale(
        stage=stage,
        position_estimate=position_estimate,
        goal_world=goal_world
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)

    print("POINTWORLD ROBUST GRASP CONTROLLER V2")

    print("Vertical alignment: enabled")

    print("Feedback-based closure: enabled")

    print("Grasp stability verification: enabled")

    print("Grasp actions: 4-15")

    print("Verification lift: enabled")

    print("Maximum grasp retries: 2")

    print("=" * 60)

    base.ManipulationStages = (
        RobustManipulationStages
    )

    base.select_action_scale = (
        select_action_scale
    )

    try:

        base.main()

    finally:

        base.ManipulationStages = OriginalStages

        base.select_action_scale = (
            original_select_action_scale
        )


if __name__ == "__main__":

    main()