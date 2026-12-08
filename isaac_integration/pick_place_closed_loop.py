"""Reliability-aware closed-loop PointWorld POMDP transport."""

import sys
import json
import copy

from pathlib import Path

import numpy as np

import simulator_client


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "zero_shots"))

from adaptive_belief import GraspAwareBelief
from terminal_placement import execute_placement
from simulator_client import IsaacSimulatorClient
from object_memory import ObjectMemory
from batch_builder import IsaacBatchBuilder
from pomdp_adapter import run_isaac_pomdp
from test_grasp_belief import get_measurement

from run_inference import (
    setup_environment,
    load_checkpoint,
    initialize_model
)


# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIR = (
    ROOT / "outputs/isaac/pick_place_final"
)

CHECKPOINT_PATH = (
    ROOT / "checkpoints/pointworld/model-best.pt"
)

MAX_GRASP_STEPS = 150
MAX_TRANSPORT_STEPS = 15

MAX_BLIND_UNCERTAINTY = 0.030
GOAL_TOLERANCE = 0.015
PLANNING_GOAL_TOLERANCE = 0.010

MAX_ACTION_SCALE = 0.5
MIN_ACTION_SCALE = 0.1

PROPRIOCEPTION_WEIGHT = 0.7

OBSERVATION_STD = 0.005
PROCESS_STD = 0.002

STATIC_PROCESS_STD = 0.0005
GRASPED_PROCESS_STD = 0.002

TRANSPORT_DISTANCE = 0.20

PHYSICS_DT = 1.0 / 60.0


# ============================================================
# OBSERVATION UTILITIES
# ============================================================

def observe(simulator, filename):

    return simulator.observe(
        OUTPUT_DIR / filename
    )


def evaluate_belief(belief, observation):

    # Ground truth is used only for evaluation.

    true_position = np.asarray(
        observation["evaluation"]["true_object_position"],
        dtype=np.float64
    )

    return {

        "true_position":
            true_position.tolist(),

        "belief_error_mm":
            float(
                np.linalg.norm(
                    belief.mean - true_position
                ) * 1000
            ),

        "belief_uncertainty_mm":
            float(belief.uncertainty * 1000)
    }


# ============================================================
# ADAPTIVE ACTION SCALING
# ============================================================

def select_action_scale(belief, goal):

    distance = float(
        np.linalg.norm(
            belief.mean[:2] - goal[:2]
        )
    )

    # At full scale, one action moves 25 mm.
    #
    # Reduce movement as the estimated object
    # approaches its destination.

    desired_motion = 0.6 * distance

    action_scale = desired_motion / 0.05

    return float(
        np.clip(
            action_scale,
            MIN_ACTION_SCALE,
            MAX_ACTION_SCALE
        )
    )


# ============================================================
# AUTOMATED GRASP ACQUISITION
# ============================================================

def acquire_grasp(simulator, history):

    memory = ObjectMemory()

    sample, points, observation = observe(
        simulator,
        "initial_observation.npz"
    )

    initial_center = get_measurement(
        points,
        observation
    )

    if initial_center is None:
        raise RuntimeError("Initial localization failed")

    belief = GraspAwareBelief(
        initial_position=initial_center,
        num_particles=128,
        initial_std=0.005,
        seed=42
    )

    cached = memory.update(
        sample=sample,
        object_points=points,
        object_center=initial_center,
        observation_index=observation["observation_index"]
    )

    if not cached:
        raise RuntimeError("Object memory initialization failed")

    print("\nINITIAL BELIEF")

    print("Object center:", initial_center)
    print("Belief mean:", belief.mean)
    print("Uncertainty (mm):", belief.uncertainty * 1000)

    simulator.initialize_grasp(initial_center)

    previous_phase = "INITIAL"
    missing_steps = 0

    for step in range(MAX_GRASP_STEPS):

        execution = simulator.grasp_step()

        phase = execution["controller_phase"]

        gripper_motion = np.asarray(
            execution["actual_displacement"],
            dtype=np.float64
        )

        gripper_opening = float(
            execution["gripper_opening"]
        )

        dt = (
            execution["executed_frames"] * PHYSICS_DT
        )

        if dt <= 0:
            raise RuntimeError("Invalid grasp duration")

        sample, points, observation = observe(
            simulator,
            "current_observation.npz"
        )

        measurement = get_measurement(
            points,
            observation
        )

        visible = measurement is not None

        recovering = (
            missing_steps > 0 and visible
        )

        if visible:

            missing_steps = 0

        else:

            missing_steps += 1

            memory.mark_missing()

        use_proprioception = (

            execution["grasp_assumed"]

            and previous_phase.endswith(".LIFT")

            and phase.endswith(".LIFT")
        )

        if use_proprioception:

            belief.predict(
                displacement=gripper_motion,
                process_std=GRASPED_PROCESS_STD,
                gripper_displacement=gripper_motion,
                grasped=True,
                missing_steps=missing_steps,
                proprioception_weight=1.0,
                dt=dt,
                gripper_opening=gripper_opening
            )

            motion_source = "proprioception_only"

        else:

            process_std = (
                GRASPED_PROCESS_STD
                if phase.endswith(".LIFT")
                else STATIC_PROCESS_STD
            )

            belief.predict(
                displacement=np.zeros(3),
                process_std=process_std,
                grasped=False,
                missing_steps=missing_steps,
                dt=dt,
                gripper_opening=gripper_opening
            )

            motion_source = "stationary_prior"

        if visible:

            belief.update(
                observation=measurement,
                observation_std=OBSERVATION_STD,
                recovering=recovering
            )

            memory.update(
                sample=sample,
                object_points=points,
                object_center=measurement,
                observation_index=observation[
                    "observation_index"
                ]
            )

        diagnostics = evaluate_belief(
            belief,
            observation
        )

        history.append({

            "stage": "grasp",

            "step": step + 1,

            "phase": phase,

            "visible": visible,

            "visible_points": len(points),

            "missing_steps": missing_steps,

            "grasp_assumed":
                bool(execution["grasp_assumed"]),

            "gripper_opening":
                gripper_opening,

            "action_duration":
                dt,

            "motion_source":
                motion_source,

            "belief_mean":
                belief.mean.tolist(),

            "prediction_diagnostics":
                copy.deepcopy(belief.last_prediction),

            **diagnostics
        })

        print(
            f"Grasp step {step + 1} | "
            f"Visible: {visible} | "
            f"Uncertainty: "
            f"{belief.uncertainty * 1000:.2f} mm"
        )

        previous_phase = phase

        if execution["grasp_complete"]:

            if not execution["grasp_assumed"]:
                raise RuntimeError("Grasp assumption failed")

            print("\nGRASP ACQUISITION COMPLETED")

            print("Belief:", belief.mean)

            print(
                "Uncertainty (mm):",
                belief.uncertainty * 1000
            )

            print(
                "Belief error (mm):",
                diagnostics["belief_error_mm"]
            )

            return (
                belief,
                memory,
                sample,
                points,
                observation,
                initial_center,
                missing_steps
            )

    raise RuntimeError("Grasp acquisition budget exceeded")


# ============================================================
# BELIEF-CONDITIONED PLANNING INPUT
# ============================================================

def build_planning_input(
    sample,
    points,
    observation,
    belief,
    memory
):

    measurement = get_measurement(
        points,
        observation
    )

    if measurement is not None:

        return sample, points, True

    reconstructed, object_points = memory.reconstruct(
        current_sample=sample,
        predicted_center=belief.mean
    )

    return reconstructed, object_points, False


# ============================================================
# MAIN CLOSED-LOOP SYSTEM
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    setup_environment()

    simulator_client.ISAAC_SCRIPT = (
        ROOT / "isaac_integration/placement_live.py"
    )

    simulator = None
    model = None
    goal = None

    history = []

    transport_completed = False

    termination_reason = "Action budget exhausted"

    try:

        simulator = IsaacSimulatorClient()

        (
            belief,
            memory,
            sample,
            points,
            observation,
            initial_center,
            missing_steps
        ) = acquire_grasp(
            simulator,
            history
        )

        # ====================================================
        # TRANSPORT GOAL
        # ====================================================

        goal = belief.mean.copy()

        goal[0] = initial_center[0]

        goal[1] = (
            initial_center[1]
            + TRANSPORT_DISTANCE
        )

        print("\nTRANSPORT INITIALIZED")

        print("Initial belief:", belief.mean)
        print("Goal:", goal)

        print(
            "Initial uncertainty (mm):",
            belief.uncertainty * 1000
        )

        # ====================================================
        # LOAD FINE-TUNED POINTWORLD
        # ====================================================

        checkpoint, args = load_checkpoint(
            str(CHECKPOINT_PATH)
        )

        args.norm_stats_path = str(
            ROOT / "stats/droid"
        )

        consecutive_holds = 0

        # ====================================================
        # CLOSED-LOOP TRANSPORT
        # ====================================================

        for step in range(MAX_TRANSPORT_STEPS):

            print("\n" + "=" * 60)

            print(
                f"TRANSPORT STEP "
                f"{step + 1}/{MAX_TRANSPORT_STEPS}"
            )

            horizontal_error = float(
                np.linalg.norm(
                    belief.mean[:2] - goal[:2]
                )
            )

            (
                planning_sample,
                planning_points,
                visible
            ) = build_planning_input(
                sample,
                points,
                observation,
                belief,
                memory
            )

            print(
                "Belief goal distance (mm):",
                horizontal_error * 1000
            )

            print(
                "Belief uncertainty (mm):",
                belief.uncertainty * 1000
            )

            print("Object visible:", visible)

            # ================================================
            # UNCERTAINTY AND GOAL GUARDS
            # ================================================

            if (
                not visible
                and belief.uncertainty
                >= MAX_BLIND_UNCERTAINTY
            ):

                termination_reason = (
                    "Blind uncertainty threshold exceeded"
                )

                break

            if horizontal_error <= PLANNING_GOAL_TOLERANCE:

                transport_completed = True

                termination_reason = (
                    "Estimated transport goal reached"
                )

                break

            # ================================================
            # ADAPTIVE ACTION SCALE
            # ================================================

            action_scale = select_action_scale(
                belief,
                goal
            )

            print("Action scale:", action_scale)

            print(
                "Nominal action distance (mm):",
                action_scale * 50
            )

            # ================================================
            # POINTWORLD BATCH BUILDER
            # ================================================

            builder = IsaacBatchBuilder(
                observation=planning_sample,
                args=args,
                object_points=planning_points,
                device="cuda:0",
                action_scale=action_scale,
                frames_per_action=5
            )

            if model is None:

                model = initialize_model(
                    checkpoint,
                    args,
                    builder.reference
                )

                model.eval()

                del checkpoint

            # ================================================
            # POMDP ACTION SELECTION
            # ================================================

            action, predicted_motion, metrics = (
                run_isaac_pomdp(
                    model=model,
                    builder=builder,
                    belief=belief,
                    goal=goal,
                    currently_visible=visible,
                    horizon=2,
                    max_evaluations=64,
                    process_std=0.005,
                    observation_std=OBSERVATION_STD,
                    max_blind_uncertainty=(
                        MAX_BLIND_UNCERTAINTY
                    ),
                    missing_probability=0.3
                )
            )

            if not metrics:

                termination_reason = (
                    "No feasible PointWorld transition"
                )

                break

            if not np.isfinite(predicted_motion).all():

                termination_reason = (
                    "Invalid model prediction"
                )

                break

            print("\nEXECUTING POMDP ACTION:", action)

            # ================================================
            # PHYSICAL EXECUTION
            # ================================================

            previous_true_position = np.asarray(
                observation["evaluation"][
                    "true_object_position"
                ],
                dtype=np.float64
            )

            uncertainty_before = float(
                belief.uncertainty
            )

            execution = simulator.execute(
                action=action,
                action_scale=action_scale
            )

            gripper_motion = np.asarray(
                execution["actual_displacement"],
                dtype=np.float64
            )

            grasp_assumed = bool(
                execution["grasp_assumed"]
            )

            gripper_opening = float(
                execution["gripper_opening"]
            )

            action_duration = float(
                execution["action_duration"]
            )

            # ================================================
            # NEXT OBSERVATION
            # ================================================

            sample, points, observation = observe(
                simulator,
                "current_observation.npz"
            )

            measurement = get_measurement(
                points,
                observation
            )

            next_visible = measurement is not None

            recovering = (
                not visible and next_visible
            )

            if next_visible:

                missing_steps = 0

            else:

                missing_steps += 1

                memory.mark_missing()

            # ================================================
            # RELIABILITY-AWARE BELIEF FUSION
            # ================================================

            belief.predict(
                displacement=predicted_motion,
                process_std=PROCESS_STD,
                gripper_displacement=gripper_motion,
                grasped=grasp_assumed,
                missing_steps=missing_steps,
                proprioception_weight=(
                    PROPRIOCEPTION_WEIGHT
                ),
                dt=action_duration,
                gripper_opening=gripper_opening
            )

            prior_mean = belief.mean.copy()

            prior_uncertainty = float(
                belief.uncertainty
            )

            prediction_diagnostics = copy.deepcopy(
                belief.last_prediction
            )

            # ================================================
            # MEASUREMENT CORRECTION
            # ================================================

            update_diagnostics = None

            if next_visible:

                belief.update(
                    observation=measurement,
                    observation_std=OBSERVATION_STD,
                    recovering=recovering
                )

                update_diagnostics = copy.deepcopy(
                    getattr(belief, "last_update", None)
                )

                memory.update(
                    sample=sample,
                    object_points=points,
                    object_center=measurement,
                    observation_index=observation[
                        "observation_index"
                    ]
                )

                if recovering:

                    print("OBJECT OBSERVATION RECOVERED")

            # ================================================
            # GROUND-TRUTH EVALUATION ONLY
            # ================================================

            diagnostics = evaluate_belief(
                belief,
                observation
            )

            true_position = np.asarray(
                diagnostics["true_position"],
                dtype=np.float64
            )

            actual_object_motion = (
                true_position - previous_true_position
            )

            prediction_error = float(
                np.linalg.norm(
                    predicted_motion
                    - actual_object_motion
                )
            )

            actual_goal_error = float(
                np.linalg.norm(
                    true_position[:2] - goal[:2]
                )
            )

            estimated_goal_error = float(
                np.linalg.norm(
                    belief.mean[:2] - goal[:2]
                )
            )

            gripper_object_disagreement = float(
                np.linalg.norm(
                    gripper_motion - actual_object_motion
                )
            )

            prior_error = float(
                np.linalg.norm(
                    prior_mean - true_position
                )
            )

            # ================================================
            # RECORD EXPERIMENT RESULTS
            # ================================================

            record = {

                "stage": "transport",

                "step": step + 1,

                "action": action,

                "action_scale": action_scale,

                "nominal_action_distance_mm":
                    action_scale * 50,

                "visible_before": visible,

                "visible_after": next_visible,

                "missing_steps": missing_steps,

                "grasp_assumed": grasp_assumed,

                "gripper_opening": gripper_opening,

                "action_duration": action_duration,

                "selected_model_points":
                    int(builder.point_mask.sum().item()),

                "adaptive_proprioception_weight":
                    prediction_diagnostics[
                        "proprioception_weight"
                    ],

                "grasp_reliability":
                    prediction_diagnostics[
                        "grasp_reliability"
                    ],

                "predicted_object_motion_mm":
                    (predicted_motion * 1000).tolist(),

                "actual_gripper_motion_mm":
                    (gripper_motion * 1000).tolist(),

                "actual_object_motion_mm":
                    (actual_object_motion * 1000).tolist(),

                "pointworld_prediction_error_mm":
                    prediction_error * 1000,

                "gripper_object_disagreement_mm":
                    gripper_object_disagreement * 1000,

                "belief_prior":
                    prior_mean.tolist(),

                "belief_mean":
                    belief.mean.tolist(),

                "prior_error_mm":
                    prior_error * 1000,

                "uncertainty_before_mm":
                    uncertainty_before * 1000,

                "prior_uncertainty_mm":
                    prior_uncertainty * 1000,

                "estimated_goal_error_mm":
                    estimated_goal_error * 1000,

                "actual_goal_error_mm":
                    actual_goal_error * 1000,

                "controller_error_mm":
                    execution["controller_error"] * 1000,

                "prediction_diagnostics":
                    prediction_diagnostics,

                "update_diagnostics":
                    update_diagnostics,

                "planning_metrics":
                    metrics,

                **diagnostics
            }

            history.append(record)

            # ================================================
            # LOGGING
            # ================================================

            print("\nTRANSPORT STEP EVALUATION")

            print("-" * 60)

            print("Action:", action)

            print("Action scale:", action_scale)

            print(
                "Predicted motion (mm):",
                predicted_motion * 1000
            )

            print(
                "Actual gripper motion (mm):",
                gripper_motion * 1000
            )

            print(
                "Actual cube motion (mm):",
                actual_object_motion * 1000
            )

            print(
                "PointWorld prediction error (mm):",
                prediction_error * 1000
            )

            print(
                "Gripper-object disagreement (mm):",
                gripper_object_disagreement * 1000
            )

            print(
                "Adaptive proprioception weight:",
                prediction_diagnostics[
                    "proprioception_weight"
                ]
            )

            print(
                "Grasp reliability:",
                prediction_diagnostics[
                    "grasp_reliability"
                ]
            )

            print(
                "Effective process std (mm):",
                np.asarray(
                    prediction_diagnostics[
                        "effective_process_std"
                    ]
                ) * 1000
            )

            print(
                "Belief error (mm):",
                diagnostics["belief_error_mm"]
            )

            print(
                "Belief uncertainty (mm):",
                belief.uncertainty * 1000
            )

            print(
                "Estimated remaining goal distance (mm):",
                estimated_goal_error * 1000
            )

            print(
                "Actual remaining goal distance (mm):",
                actual_goal_error * 1000
            )

            print("Object visible:", next_visible)

            # ================================================
            # EXECUTION GUARDS
            # ================================================

            if not grasp_assumed:

                termination_reason = (
                    "Grasp assumption no longer valid"
                )

                break

            if (
                not next_visible
                and belief.uncertainty
                >= MAX_BLIND_UNCERTAINTY
            ):

                termination_reason = (
                    "Blind uncertainty threshold exceeded"
                )

                break

            if estimated_goal_error <= PLANNING_GOAL_TOLERANCE:

                transport_completed = True

                termination_reason = (
                    "Estimated transport goal reached"
                )

                break

            if action == "hold":

                consecutive_holds += 1

            else:

                consecutive_holds = 0

            if consecutive_holds >= 2:

                termination_reason = (
                    "Planner selected consecutive holds"
                )

                break

        if transport_completed:

            execute_placement(
                simulator=simulator,
                belief=belief,
                goal=goal,
                output_dir=OUTPUT_DIR
            )

    except Exception as exc:

        termination_reason = repr(exc)

        raise

    finally:

        grasp_records = [
            r for r in history
            if r["stage"] == "grasp"
        ]

        transport_records = [
            r for r in history
            if r["stage"] == "transport"
        ]

        final_record = (
            transport_records[-1]
            if transport_records
            else {}
        )

        actual_goal_error = final_record.get(
            "actual_goal_error_mm"
        )

        actual_success = (

            actual_goal_error is not None

            and actual_goal_error
            <= GOAL_TOLERANCE * 1000
        )

        def mean_metric(key):

            if not transport_records:
                return None

            return float(
                np.mean([
                    r[key]
                    for r in transport_records
                ])
            )

        summary = {

            "experiment":
                "pointworld_pomdp_reliability_aware",

            "estimated_transport_completed":
                transport_completed,

            "actual_horizontal_goal_reached":
                bool(actual_success),

            "termination_reason":
                termination_reason,

            "grasp_steps":
                len(grasp_records),

            "transport_steps":
                len(transport_records),

            "blind_motion_steps":
                sum(
                    not r["visible_before"]
                    and r["action"] != "hold"
                    for r in transport_records
                ),

            "blind_hold_steps":
                sum(
                    not r["visible_before"]
                    and r["action"] == "hold"
                    for r in transport_records
                ),

            "final_belief_error_mm":
                final_record.get("belief_error_mm"),

            "final_belief_uncertainty_mm":
                final_record.get(
                    "belief_uncertainty_mm"
                ),

            "final_actual_goal_error_mm":
                actual_goal_error,

            "mean_pointworld_prediction_error_mm":
                mean_metric(
                    "pointworld_prediction_error_mm"
                ),

            "mean_transport_belief_error_mm":
                mean_metric("belief_error_mm"),

            "mean_proprioception_weight":
                mean_metric(
                    "adaptive_proprioception_weight"
                ),

            "mean_grasp_reliability":
                mean_metric("grasp_reliability"),

            "mean_gripper_object_disagreement_mm":
                mean_metric(
                    "gripper_object_disagreement_mm"
                ),

            "goal":
                goal.tolist()
                if goal is not None
                else None,

            "configuration": {

                "max_blind_uncertainty_mm":
                    MAX_BLIND_UNCERTAINTY * 1000,

                "goal_tolerance_mm":
                    GOAL_TOLERANCE * 1000,

                "base_proprioception_weight":
                    PROPRIOCEPTION_WEIGHT,

                "max_proprioception_weight":
                    0.95,

                "min_action_scale":
                    MIN_ACTION_SCALE,

                "max_action_scale":
                    MAX_ACTION_SCALE,

                "transport_distance":
                    TRANSPORT_DISTANCE,

                "process_std":
                    PROCESS_STD,

                "observation_std":
                    OBSERVATION_STD,

                "max_transport_steps":
                    MAX_TRANSPORT_STEPS
            },

            "history": history
        }

        output_path = (
            OUTPUT_DIR / "closed_loop_history.json"
        )

        try:

            with open(output_path, "w") as file:

                json.dump(
                    summary,
                    file,
                    indent=4
                )

        finally:

            if simulator is not None:
                simulator.close()

        print("\n" + "=" * 60)

        print("RELIABILITY-AWARE CLOSED-LOOP RESULTS")

        print("=" * 60)

        print(
            "Estimated transport completed:",
            transport_completed
        )

        print(
            "Actual horizontal goal reached:",
            actual_success
        )

        print(
            "Grasp steps:",
            summary["grasp_steps"]
        )

        print(
            "Transport steps:",
            summary["transport_steps"]
        )

        print(
            "Blind motion steps:",
            summary["blind_motion_steps"]
        )

        print(
            "Blind hold steps:",
            summary["blind_hold_steps"]
        )

        print(
            "Final belief error (mm):",
            summary["final_belief_error_mm"]
        )

        print(
            "Final uncertainty (mm):",
            summary["final_belief_uncertainty_mm"]
        )

        print(
            "Mean PointWorld prediction error (mm):",
            summary[
                "mean_pointworld_prediction_error_mm"
            ]
        )

        print(
            "Mean transport belief error (mm):",
            summary[
                "mean_transport_belief_error_mm"
            ]
        )

        print(
            "Mean proprioception weight:",
            summary["mean_proprioception_weight"]
        )

        print(
            "Mean grasp reliability:",
            summary["mean_grasp_reliability"]
        )

        print(
            "Final actual goal error (mm):",
            actual_goal_error
        )

        print("Termination:", termination_reason)

        print("Results:", output_path)


if __name__ == "__main__":

    main()


