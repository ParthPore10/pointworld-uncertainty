"""Test persistent object belief during Isaac grasp acquisition."""

import sys
import json

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from planning.belief import ParticleBelief

from simulator_client import IsaacSimulatorClient

from object_memory import ObjectMemory


OUTPUT_DIR = ROOT / "outputs/isaac/belief_test"

CUBE_SIZE = 0.0515

MAX_GRASP_STEPS = 150

INITIAL_STD = 0.005

OBSERVATION_STD = 0.005

STATIC_PROCESS_STD = 0.0005

GRASPED_PROCESS_STD = 0.002


def get_measurement(object_points, observation):

    if not observation["object_visible"]:
        return None

    if len(object_points) < 10:
        return None

    points = np.asarray(
        object_points,
        dtype=np.float64
    )

    minimum = points.min(axis=0)

    maximum = points.max(axis=0)

    extent = maximum - minimum

    # Reject narrow or incomplete detections.

    if min(extent[:2]) < 0.020:
        return None

    # Initially assume an approximately horizontal
    # visible top surface.

    if extent[2] > 0.015:
        return None

    center = (
        minimum + maximum
    ) / 2.0

    center[2] = (
        maximum[2] - CUBE_SIZE / 2.0
    )

    return center


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    simulator = None

    history = []

    memory = ObjectMemory()

    consecutive_missing = 0

    grasp_completed = False

    try:

        simulator = IsaacSimulatorClient()

        # ====================================================
        # INITIAL OBSERVATION
        # ====================================================

        sample, object_points, observation = (
            simulator.observe(
                OUTPUT_DIR / "initial_observation.npz"
            )
        )

        initial_center = get_measurement(
            object_points,
            observation
        )

        if initial_center is None:

            raise RuntimeError(
                "Initial visual localization failed."
            )

        belief = ParticleBelief(
            initial_position=initial_center,
            num_particles=128,
            initial_std=INITIAL_STD,
            seed=42
        )

        cached = memory.update(
            sample=sample,
            object_points=object_points,
            object_center=initial_center,
            observation_index=observation[
                "observation_index"
            ]
        )

        if not cached:

            raise RuntimeError(
                "Initial object memory failed."
            )

        print("\nBELIEF INITIALIZED")

        print("-" * 60)

        print("Initial visual center:", initial_center)

        print("Initial belief mean:", belief.mean)

        print(
            "Initial uncertainty (mm):",
            belief.uncertainty * 1000
        )

        print(
            "Cached object points:",
            len(memory.object_points)
        )

        simulator.initialize_grasp(
            initial_center
        )

        previous_phase = "INITIAL"

        # ====================================================
        # AUTOMATED GRASP ACQUISITION
        # ====================================================

        for step in range(MAX_GRASP_STEPS):

            print("\n" + "=" * 60)

            print(
                f"GRASP BELIEF STEP {step + 1}"
            )

            execution = simulator.grasp_step()

            phase = execution[
                "controller_phase"
            ]

            gripper_motion = np.asarray(
                execution["actual_displacement"],
                dtype=np.float64
            )

            grasp_assumed = bool(
                execution["grasp_assumed"]
            )

            # Only use gripper motion when the robot
            # is already in the lift phase.
            #
            # A transition step may contain both
            # grasping and lifting motion.

            already_lifting = (
                previous_phase.endswith(".LIFT")
                and phase.endswith(".LIFT")
            )

            use_proprioception = (
                grasp_assumed
                and already_lifting
            )

            # =================================================
            # RECEIVE NEXT OBSERVATION
            # =================================================

            sample, object_points, observation = (
                simulator.observe(
                    OUTPUT_DIR / "current_observation.npz"
                )
            )

            measurement = get_measurement(
                object_points,
                observation
            )

            visible = measurement is not None

            previously_missing = (
                consecutive_missing > 0
            )

            if visible:

                consecutive_missing = 0

            else:

                consecutive_missing += 1

                memory.mark_missing()

            # =================================================
            # BELIEF PREDICTION
            # =================================================

            if use_proprioception:

                # Proprioception-only baseline.
                #
                # No PointWorld prediction is available
                # during this initial integration test.

                belief.predict(
                    displacement=gripper_motion,
                    process_std=GRASPED_PROCESS_STD,
                    gripper_displacement=gripper_motion,
                    grasped=True,
                    missing_steps=consecutive_missing,
                    proprioception_weight=1.0
                )

                motion_source = "proprioception_only"

            else:

                # Before grasping, assume the cube
                # remains approximately stationary.

                process_std = STATIC_PROCESS_STD

                if phase.endswith(".LIFT"):

                    # Additional uncertainty for the
                    # grasp-to-lift transition.

                    process_std = GRASPED_PROCESS_STD

                belief.predict(
                    displacement=np.zeros(3),
                    process_std=process_std,
                    grasped=False,
                    missing_steps=consecutive_missing
                )

                motion_source = "stationary_prior"

            prior_mean = belief.mean.copy()

            # =================================================
            # MEASUREMENT CORRECTION
            # =================================================

            if visible:

                belief.update(
                    observation=measurement,
                    observation_std=OBSERVATION_STD,
                    recovering=previously_missing
                )

                memory.update(
                    sample=sample,
                    object_points=object_points,
                    object_center=measurement,
                    observation_index=observation[
                        "observation_index"
                    ]
                )

                reconstructed_points = object_points

            else:

                reconstructed_points = (
                    memory.predict_object_points(
                        belief.mean
                    )
                )

            # =================================================
            # GROUND-TRUTH EVALUATION ONLY
            # =================================================

            true_position = np.asarray(
                observation["evaluation"][
                    "true_object_position"
                ],
                dtype=np.float64
            )

            belief_error = float(
                np.linalg.norm(
                    belief.mean - true_position
                )
            )

            prior_error = float(
                np.linalg.norm(
                    prior_mean - true_position
                )
            )

            record = {

                "step": step + 1,

                "phase": phase,

                "object_visible": visible,

                "visible_points": len(object_points),

                "missing_steps": consecutive_missing,

                "grasp_assumed": grasp_assumed,

                "grasp_complete":
                    execution["grasp_complete"],

                "motion_source": motion_source,

                "gripper_motion":
                    gripper_motion.tolist(),

                "belief_mean":
                    belief.mean.tolist(),

                "belief_uncertainty":
                    belief.uncertainty,

                "true_object_position":
                    true_position.tolist(),

                "prior_error_mm":
                    prior_error * 1000,

                "belief_error_mm":
                    belief_error * 1000,

                "reconstructed_points":
                    len(reconstructed_points),

                "prediction_diagnostics":
                    belief.last_prediction
            }

            history.append(record)

            print("Phase:", phase)

            print("Object visible:", visible)

            print(
                "Visible points:",
                len(object_points)
            )

            print(
                "Consecutive missing:",
                consecutive_missing
            )

            print("Motion source:", motion_source)

            print("Belief mean:", belief.mean)

            print(
                "Belief uncertainty (mm):",
                round(belief.uncertainty * 1000, 3)
            )

            print(
                "Belief error (mm):",
                round(belief_error * 1000, 3)
            )

            print(
                "Available object points:",
                len(reconstructed_points)
            )

            previous_phase = phase

            if execution["grasp_complete"]:

                grasp_completed = True

                print("\nGRASP ACQUISITION COMPLETE")

                break

        # ====================================================
        # SAVE FINAL BELIEF-CONDITIONED OBSERVATION
        # ====================================================

        if grasp_completed:

            if visible:

                planning_sample = sample

                planning_object_points = object_points

            else:

                (
                    planning_sample,
                    planning_object_points
                ) = memory.reconstruct(
                    current_sample=sample,
                    predicted_center=belief.mean
                )

            output_path = (
                OUTPUT_DIR
                / "belief_conditioned_observation.npz"
            )

            np.savez_compressed(
                output_path,
                **planning_sample,
                observed_object_points=planning_object_points,
                belief_particles=belief.particles,
                belief_weights=belief.weights,
                belief_mean=belief.mean,
                belief_covariance=belief.covariance
            )

            print("\nBELIEF-CONDITIONED OBSERVATION SAVED")

            print(output_path)

    finally:

        history_path = (
            OUTPUT_DIR / "belief_history.json"
        )

        with open(history_path, "w") as file:

            json.dump(
                history,
                file,
                indent=4
            )

        if simulator is not None:

            simulator.close()

    # ========================================================
    # FINAL RESULTS
    # ========================================================

    print("\n" + "=" * 60)

    print("GRASP BELIEF TEST RESULTS")

    print("=" * 60)

    print("Grasp acquisition completed:", grasp_completed)

    print("Total steps:", len(history))

    missing = [
        item for item in history
        if not item["object_visible"]
    ]

    print(
        "Missing observation steps:",
        len(missing)
    )

    if history:

        print(
            "Final belief error (mm):",
            history[-1]["belief_error_mm"]
        )

        print(
            "Final belief uncertainty (mm):",
            history[-1]["belief_uncertainty"] * 1000
        )

    if missing:

        errors = [
            item["belief_error_mm"]
            for item in missing
        ]

        print(
            "Mean occluded belief error (mm):",
            float(np.mean(errors))
        )

        print(
            "Max occluded belief error (mm):",
            float(np.max(errors))
        )

    print("History:", history_path)

    if not grasp_completed:

        raise RuntimeError(
            "Grasp acquisition budget exhausted."
        )


if __name__ == "__main__":

    main()