"""3D geometry-aware PointWorld planning with adaptive belief and POMDP."""

import os
import sys
import copy
import json
import argparse
import subprocess
import tempfile

from datetime import datetime
from pathlib import Path
from contextlib import redirect_stdout

import numpy as np
import torch

from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "zero_shots"))

from run_inference import (
    setup_environment,
    load_checkpoint,
    initialize_model
)

from planning.belief import ParticleBelief
from planning.batch_builder import PointWorldBatchBuilder
from planning.pointworld import PointWorldEvaluator
from planning.pomdp_adapter import run_pointworld_pomdp

from planning.planner import (
    UncertaintyAwareGoal,
    run_planning
)

from planning.actions import (
    COARSE_SCALE,
    FINE_SCALE,
    PRECISION_SCALE
)


LIBERO_PYTHON = (
    Path.home() / "work/envs/libero/bin/python"
)


# ============================================================
# SIMULATOR COMMUNICATION
# ============================================================

class Simulator:

    def __init__(self, args):

        command = [
            str(LIBERO_PYTHON),
            str(ROOT / "planning/libero_live.py"),
            "--task-id", str(args.task_id),
            "--demo-id", str(args.demo_id),
            "--start-frame", str(args.start_frame)
        ]

        if args.object_name:
            command.extend([
                "--object-name",
                args.object_name
            ])

        environment = os.environ.copy()

        environment["MUJOCO_GL"] = "egl"
        environment["PYTHONUNBUFFERED"] = "1"

        environment["PATH"] = (
            str(LIBERO_PYTHON.parent)
            + os.pathsep
            + environment.get("PATH", "")
        )

        environment["OPENBLAS_NUM_THREADS"] = "1"
        environment["OMP_NUM_THREADS"] = "1"
        environment["MKL_NUM_THREADS"] = "1"

        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=environment
        )

        response = self.receive()

        if response["status"] != "ready":
            raise RuntimeError(response)

        self.corruption = response.get(
            "observation_corruption",
            {}
        )

        print("Simulator ready")
        print("Task:", response["task"])
        print("Corruption:", self.corruption)

    def receive(self):

        while True:

            line = self.process.stdout.readline()

            if not line:
                raise RuntimeError(
                    "LIBERO subprocess terminated"
                )

            try:
                message = json.loads(line)

            except json.JSONDecodeError:
                print(line.rstrip())
                continue

            if (
                isinstance(message, dict)
                and "status" in message
            ):
                return message

    def request(self, operation, **kwargs):

        message = {
            "operation": operation,
            **kwargs
        }

        self.process.stdin.write(
            json.dumps(message) + "\n"
        )

        self.process.stdin.flush()

        response = self.receive()

        if response["status"] == "error":
            raise RuntimeError(
                response["message"]
            )

        return response

    def observe(self, path):

        response = self.request(
            "observe",
            path=str(path)
        )

        with np.load(
            path,
            allow_pickle=False
        ) as data:

            sample = {
                key: data[key].copy()
                for key in data.files
            }

        object_points = sample.pop(
            "observed_object_points"
        )

        sample.pop(
            "observed_plate_points",
            None
        )

        for key in ["__key__", "__domain__"]:
            sample[key] = str(
                sample[key].item()
            )

        return sample, object_points, response

    def execute(self, action, action_scale=0.5):

        return self.request(
            "execute",
            action=action,
            action_scale=float(action_scale)
        )

    def close(self):

        if self.process.poll() is not None:
            return

        try:

            self.process.stdin.write(
                json.dumps({
                    "operation": "close"
                }) + "\n"
            )

            self.process.stdin.flush()
            self.process.wait(timeout=10)

        except Exception:

            self.process.kill()
            self.process.wait()


# ============================================================
# GEOMETRY-AWARE OBSERVATIONS
# ============================================================

def get_valid_bowl_base(observation):

    geometry = (
        observation.get("object_geometry")
        or {}
    )

    if not geometry.get("valid", False):
        return None

    if geometry.get("reference") != "bowl_base":
        return None

    center = observation.get(
        "object_centroid"
    )

    if center is None:
        return None

    center = np.asarray(
        center,
        dtype=np.float64
    ).reshape(3)

    if not np.isfinite(center).all():
        return None

    return center


def get_valid_bowl_rim(observation):

    geometry = (
        observation.get("object_geometry")
        or {}
    )

    if not geometry.get("valid", False):
        return None

    rim = geometry.get(
        "estimated_rim_center"
    )

    if rim is None:
        return None

    rim = np.asarray(
        rim,
        dtype=np.float64
    ).reshape(3)

    if not np.isfinite(rim).all():
        return None

    return rim


def get_observation_std(observation, base_std):

    diagnostics = (
        observation.get("object_geometry")
        or {}
    )

    if get_valid_bowl_base(observation) is None:
        return None

    fit_rmse = float(
        diagnostics.get(
            "fit_rmse",
            base_std
        )
    )

    if not np.isfinite(fit_rmse):
        return None

    effective_std = np.clip(
        max(
            base_std * 0.5,
            fit_rmse * 2.0
        ),
        0.005,
        base_std
    )

    return float(effective_std)


def get_localization_metrics(observation):

    keys = (
        "raw_object_centroid",
        "raw_plate_centroid",
        "object_centroid",
        "plate_centroid",
        "object_geometry",
        "plate_geometry",
        "raw_object_error",
        "geometry_object_error",
        "raw_plate_error",
        "geometry_plate_error",
        "true_object_position",
        "true_plate_position",
        "true_horizontal_error",
        "bowl_tilt_deg",
        "true_object_rotation",
        "geometry_snapshot",
        "observation_corruption",
        "observation_index",
        "dropout_active",
        "removed_object_points"
    )

    return {
        key: observation.get(key)
        for key in keys
    }


def print_localization_metrics(observation):

    object_geometry = (
        observation.get("object_geometry")
        or {}
    )

    plate_geometry = (
        observation.get("plate_geometry")
        or {}
    )

    print(
        "Object localization:",
        object_geometry.get("method")
    )

    print(
        "Plate localization:",
        plate_geometry.get("method")
    )

    if object_geometry.get("valid", False):

        print(
            "Estimated bowl tilt (degrees):",
            object_geometry.get(
                "estimated_tilt_deg"
            )
        )

    metric_names = {

        "raw_object_error":
            "Raw bowl localization error",

        "geometry_object_error":
            "3D bowl localization error",

        "raw_plate_error":
            "Raw plate localization error",

        "geometry_plate_error":
            "Geometry plate localization error",

        "true_horizontal_error":
            "True horizontal placement error"
    }

    for key, label in metric_names.items():

        value = observation.get(key)

        if value is not None:

            print(
                f"{label} (mm):",
                float(value) * 1000
            )


# ============================================================
# PERSISTENT SCENE MEMORY
# ============================================================

class SceneMemory:

    """
    Cache the most recent valid scene.

    During missing observations, reconstruct the object
    point cloud using the current particle belief.

    Current robot proprioception remains available.
    """

    def __init__(self):

        self.sample = None
        self.object_points = None
        self.object_base = None
        self.observation_index = None

        self.camera_object_masks = {}

        self.missing_steps = 0

    @property
    def available(self):

        return (
            self.sample is not None
            and self.object_points is not None
            and self.object_base is not None
        )

    def update(
        self,
        sample,
        object_points,
        object_base,
        observation_index
    ):

        if (
            object_base is None
            or len(object_points) == 0
        ):
            return False

        object_points = np.asarray(
            object_points,
            dtype=np.float32
        ).reshape(-1, 3)

        object_base = np.asarray(
            object_base,
            dtype=np.float64
        ).reshape(3)

        if not np.isfinite(object_base).all():
            return False

        if not np.isfinite(object_points).all():
            return False

        tree = cKDTree(object_points)

        camera_masks = {}

        for key, value in sample.items():

            if (
                key.startswith("camera_")
                and key.endswith("_scene_flows")
            ):

                camera_points = np.asarray(
                    value[0]
                )

                distances, _ = tree.query(
                    camera_points,
                    k=1
                )

                camera_masks[key] = (
                    distances <= 0.0001
                )

        if not camera_masks:
            return False

        if not any(
            np.any(mask)
            for mask in camera_masks.values()
        ):
            return False

        self.sample = copy.deepcopy(sample)

        self.object_points = (
            object_points.copy()
        )

        self.object_base = object_base.copy()

        self.observation_index = observation_index

        self.camera_object_masks = camera_masks

        self.missing_steps = 0

        return True

    def mark_missing(self):

        self.missing_steps += 1

    def reconstruct(
        self,
        current_sample,
        predicted_base
    ):

        if not self.available:

            raise RuntimeError(
                "No valid cached scene available"
            )

        predicted_base = np.asarray(
            predicted_base,
            dtype=np.float64
        ).reshape(3)

        if not np.isfinite(predicted_base).all():

            raise ValueError(
                "Invalid predicted bowl base"
            )

        translation = (
            predicted_base - self.object_base
        )

        reconstructed = copy.deepcopy(
            self.sample
        )

        robot_keys = (
            "robot_flows",
            "robot_normals",
            "robot_colors",
            "right_gripper_pose",
            "right_gripper_open",
            "joint_positions",
            "finger_positions"
        )

        for key in robot_keys:

            if key in current_sample:

                reconstructed[key] = (
                    current_sample[key].copy()
                )

        metadata_keys = (
            "__key__",
            "__domain__",
            "task_id",
            "demo_id",
            "start_frame",
            "frame_indices"
        )

        for key in metadata_keys:

            if key in current_sample:

                reconstructed[key] = copy.deepcopy(
                    current_sample[key]
                )

        for key, mask in (
            self.camera_object_masks.items()
        ):

            flows = reconstructed[key].copy()

            flows[:, mask, :] += translation.astype(
                flows.dtype
            )

            reconstructed[key] = flows

        reconstructed_object_points = (
            self.object_points
            + translation.astype(np.float32)
        )

        print(
            "Cached scene observation:",
            self.observation_index
        )

        print(
            "Predicted scene translation (mm):",
            translation * 1000
        )

        print(
            "Reconstructed object points:",
            len(reconstructed_object_points)
        )

        return (
            reconstructed,
            reconstructed_object_points
        )


# ============================================================
# DROPOUT RECOVERY POLICY
# ============================================================

def can_plan_without_observation(
    belief,
    scene_memory,
    stage,
    args
):

    if args.mode != "belief":
        return False, "No persistent belief"

    if belief is None:
        return False, "Belief unavailable"

    if not scene_memory.available:
        return False, "Cached scene unavailable"

    if stage != "TRANSPORT":
        return False, "Stage requires observation"

    if (
        scene_memory.missing_steps
        > args.max_prediction_steps
    ):
        return False, "Prediction horizon exceeded"

    uncertainty = float(
        belief.uncertainty
    )

    if not np.isfinite(uncertainty):
        return False, "Invalid belief uncertainty"

    if uncertainty > args.max_blind_uncertainty:
        return False, "Belief uncertainty too high"

    return True, "Bounded prediction-only planning"


# ============================================================
# CLOSED-LOOP POINTWORLD SCORER
# ============================================================

class ClosedLoopGoal(UncertaintyAwareGoal):

    def __init__(
        self,
        target,
        point_mask,
        initial_scene,
        belief=None,
        process_std=0.005
    ):

        super().__init__(
            target=target,
            point_mask=point_mask,
            initial_scene=initial_scene,
            belief=belief,
            process_std=process_std
        )

        self.first_step_motion = {}

    def __call__(
        self,
        prefix,
        output,
        batch,
        endpoint
    ):

        result = super().__call__(
            prefix,
            output,
            batch,
            endpoint
        )

        if result.feasible:

            next_points = output[
                "scene_flows"
            ][0, 1, self.point_mask]

            initial_points = batch[
                "scene_flows"
            ][0, 0, self.point_mask]

            displacement = (
                next_points - initial_points
            ).mean(dim=0)

            self.first_step_motion[
                tuple(prefix)
            ] = (
                displacement
                .detach()
                .cpu()
                .numpy()
            )

        return result


# ============================================================
# POINTWORLD REFERENCE BATCH
# ============================================================

def build_reference(builder):

    with open(os.devnull, "w") as devnull:

        with redirect_stdout(devnull):

            reference, _ = builder(
                ("hold",)
            )

    return reference


def get_coordinate_shift(builder):

    shift = np.asarray(
        builder.shift_amount,
        dtype=np.float32
    ).reshape(3)

    if not np.isfinite(shift).all():

        raise RuntimeError(
            "Invalid PointWorld coordinate shift"
        )

    return shift.copy()


def get_object_mask(
    reference,
    object_points,
    shift
):

    initial_scene = reference[
        "scene_flows"
    ][0, 0]

    world_scene = (
        initial_scene
        .detach()
        .cpu()
        .numpy()
        - shift
    )

    tree = cKDTree(object_points)

    distances, _ = tree.query(
        world_scene,
        k=1
    )

    mask = torch.as_tensor(
        distances < 0.008,
        device=initial_scene.device
    )

    valid = reference[
        "scene_exists"
    ][0, 0].bool()

    return mask & valid


# ============================================================
# UNIFIED BEAM AND POMDP PLANNING
# ============================================================

def plan_action(
    model,
    builder,
    reference,
    point_mask,
    goal_world,
    shift,
    belief,
    args,
    object_center_world,
    forced_action=None,
    current_stage=None,
    currently_visible=True
):

    initial_scene = reference[
        "scene_flows"
    ][0, 0].clone()

    def build_checked_batch(prefix):

        with open(os.devnull, "w") as devnull:

            with redirect_stdout(devnull):

                batch, endpoint = builder(
                    prefix
                )

        torch.testing.assert_close(
            batch["scene_flows"][0, 0],
            initial_scene,
            rtol=0,
            atol=1e-6
        )

        return batch, endpoint

    # ========================================================
    # POMDP BELIEF-TREE SEARCH
    # ========================================================

    use_pomdp = (
        args.planner == "pomdp"
        and args.mode == "belief"
        and belief is not None
        and current_stage == "TRANSPORT"
        and forced_action is None
    )

    if use_pomdp:

        # The POMDP operates in world coordinates.
        # Do not translate its particles into the PointWorld
        # surface-centroid coordinate system.
        #
        # Incremental PointWorld displacement is unaffected
        # by the constant coordinate translation.

        action, predicted_motion, metrics = (
            run_pointworld_pomdp(
                model=model,
                build_batch=build_checked_batch,
                point_mask=point_mask,
                belief=belief,
                goal=goal_world,
                currently_visible=currently_visible,
                horizon=args.horizon,
                observation_samples=(
                    args.pomdp_observation_samples
                ),
                missing_probability=(
                    args.pomdp_missing_probability
                ),
                process_std=args.process_std,
                observation_std=args.observation_std,
                risk_weight=args.risk_weight,
                uncertainty_weight=(
                    args.pomdp_uncertainty_weight
                ),
                max_blind_uncertainty=(
                    args.max_blind_uncertainty
                ),
                max_evaluations=(
                    args.pomdp_max_evaluations
                ),
                allowed_actions=None,
                seed=42
            )
        )

        return (
            action,
            predicted_motion,
            metrics
        )

    # ========================================================
    # EXISTING BEAM-SEARCH BASELINE
    # ========================================================

    surface_centroid = initial_scene[
        point_mask
    ].mean(dim=0)

    object_center_model = torch.as_tensor(
        np.asarray(object_center_world) + shift,
        dtype=initial_scene.dtype,
        device=initial_scene.device
    )

    goal_model = torch.as_tensor(
        np.asarray(goal_world) + shift,
        dtype=initial_scene.dtype,
        device=initial_scene.device
    )

    surface_offset = (
        surface_centroid
        - object_center_model
    )

    required_displacement = (
        goal_model
        - object_center_model
    )

    target = initial_scene.clone()

    target[point_mask] += (
        required_displacement
    )

    active_belief = None

    if args.mode == "belief":

        active_belief = copy.deepcopy(
            belief
        )

        offset_numpy = (
            surface_offset
            .detach()
            .cpu()
            .numpy()
        )

        active_belief.particles += (
            shift + offset_numpy
        )

    scorer = ClosedLoopGoal(
        target=target,
        point_mask=point_mask,
        initial_scene=initial_scene,
        belief=active_belief,
        process_std=args.process_std
    )

    evaluator = PointWorldEvaluator(
        model=model,
        build_batch=build_checked_batch,
        score=scorer
    )

    # ========================================================
    # FORCED MANIPULATION ACTION
    # ========================================================

    if forced_action is not None:

        sequence = (forced_action,)

        evaluation = evaluator(sequence)

        if not evaluation.feasible:

            return (
                "hold",
                np.zeros(3, dtype=np.float32),
                {}
            )

        metrics = dict(
            scorer.metrics[sequence]
        )

        metrics["planner"] = "forced"

        return (
            forced_action,
            scorer.first_step_motion[sequence],
            metrics
        )

    # ========================================================
    # NORMAL BEAM SEARCH
    # ========================================================

    risk_weight = (
        0.0
        if args.mode == "deterministic"
        else args.risk_weight
    )

    result = run_planning(
        evaluator=evaluator,
        scorer=scorer,
        risk_weight=risk_weight,
        horizon=args.horizon,
        beam_width=args.beam_width
    )

    if result.best is None:

        return (
            "hold",
            np.zeros(3, dtype=np.float32),
            {}
        )

    sequence = tuple(
        result.best.actions
    )

    metrics = dict(
        scorer.metrics[sequence]
    )

    metrics["planner"] = "beam"

    return (
        result.first_action,
        scorer.first_step_motion[sequence],
        metrics
    )


# ============================================================
# GEOMETRIC APPROACH POLICY
# ============================================================

def direction_to_target(current, target):

    delta = (
        np.asarray(target)
        - np.asarray(current)
    )

    axis = int(
        np.argmax(np.abs(delta))
    )

    if abs(delta[axis]) < 0.003:
        return "hold"

    directions = [
        ("forward", "backward"),
        ("left", "right"),
        ("up", "down")
    ]

    return directions[axis][
        0 if delta[axis] > 0 else 1
    ]


# ============================================================
# ADAPTIVE ACTION SCALING
# ============================================================

def select_action_scale(
    stage,
    position_estimate,
    goal_world
):

    if stage in (
        "APPROACH",
        "GRASP",
        "LIFT"
    ):
        return COARSE_SCALE

    if stage == "RELEASE":
        return FINE_SCALE

    if (
        position_estimate is None
        or goal_world is None
    ):
        return PRECISION_SCALE

    distance = np.linalg.norm(
        np.asarray(position_estimate)
        - np.asarray(goal_world)
    )

    if distance > 0.060:
        return COARSE_SCALE

    if distance > 0.020:
        return FINE_SCALE

    return PRECISION_SCALE


# ============================================================
# MANIPULATION STAGES
# ============================================================

class ManipulationStages:

    def __init__(
        self,
        object_centroid,
        plate_centroid,
        object_points
    ):

        self.stage = "APPROACH"

        self.stage_steps = 0

        self.failure_reason = None

        self.initial_object = np.asarray(
            object_centroid,
            dtype=np.float64
        )

        self.plate = np.asarray(
            plate_centroid,
            dtype=np.float64
        )

        self.object_bottom_offset = 0.0

        self.lift_height = 0.09

        self.grasp_distance = 0.025

        self.transport_tolerance = 0.010

        self.placement_tolerance = 0.008

        self.vertical_placement_tolerance = 0.010

        self.release_clearance = 0.008

        self.clearance_z = max(
            self.initial_object[2],
            self.plate[2]
        ) + self.lift_height

        self.placement_z = (
            self.plate[2]
            + self.release_clearance
        )

        self.max_stage_steps = {

            "APPROACH": 30,
            "GRASP": 5,
            "LIFT": 25,
            "TRANSPORT": 60,
            "LOWER": 40,
            "RELEASE": 15
        }

    def transition(self, new_stage):

        print(
            f"\nSTAGE TRANSITION: "
            f"{self.stage} -> {new_stage}"
        )

        self.stage = new_stage

        self.stage_steps = 0

    def fail(self, reason):

        self.failure_reason = reason

        self.transition("FAILED")

    def current_goal(
        self,
        position_estimate=None
    ):

        if self.stage in (
            "APPROACH",
            "GRASP"
        ):

            if position_estimate is not None:

                return np.asarray(
                    position_estimate,
                    dtype=np.float64
                ).copy()

            return self.initial_object.copy()

        if self.stage == "LIFT":

            goal = self.initial_object.copy()

            goal[2] = self.clearance_z

            return goal

        goal = self.plate.copy()

        if self.stage == "TRANSPORT":
            goal[2] = self.clearance_z

        else:
            goal[2] = self.placement_z

        return goal

    def select(
        self,
        observation,
        object_points,
        position_estimate
    ):

        if observation.get("task_success") is True:

            self.transition("SUCCESS")

            return None, None

        if self.stage in (
            "SUCCESS",
            "FAILED"
        ):
            return None, None

        gripper = np.asarray(
            observation["gripper_position"],
            dtype=np.float64
        )

        opening = float(
            observation["gripper_opening"]
        )

        observed_base = get_valid_bowl_base(
            observation
        )

        # ====================================================
        # MISSING OBSERVATION
        # ====================================================

        if observed_base is None:

            return (
                "hold",
                self.current_goal(
                    position_estimate
                )
            )

        # ====================================================
        # RELEASE
        # ====================================================

        if self.stage == "RELEASE":

            goal = self.plate.copy()

            goal[2] = self.placement_z

            if (
                self.stage_steps >= 4
                and opening >= 0.70
            ):

                if self.stage_steps < 10:
                    return "up", goal

                return "hold", goal

            return "release", goal

        if position_estimate is None:
            return "hold", self.current_goal()

        obj = np.asarray(
            position_estimate,
            dtype=np.float64
        )

        # ====================================================
        # APPROACH
        # ====================================================

        if self.stage == "APPROACH":

            rim_center = get_valid_bowl_rim(
                observation
            )

            if (
                len(object_points) == 0
                or rim_center is None
            ):
                return "hold", obj.copy()

            nearest_distance = np.linalg.norm(
                object_points - gripper,
                axis=1
            ).min()

            xy_distance = np.linalg.norm(
                gripper[:2] - rim_center[:2]
            )

            print(
                "Gripper-object surface distance (mm):",
                nearest_distance * 1000
            )

            print(
                "Gripper-rim horizontal distance (mm):",
                xy_distance * 1000
            )

            if (
                nearest_distance <= self.grasp_distance
                and xy_distance <= 0.055
            ):

                self.transition("GRASP")

                return "grasp", obj.copy()

            if opening < 0.70:
                return "release", obj.copy()

            approach_target = rim_center.copy()

            approach_target[2] += 0.015

            action = direction_to_target(
                gripper,
                approach_target
            )

            return action, obj.copy()

        # ====================================================
        # GRASP
        # ====================================================

        if self.stage == "GRASP":

            print(
                "Gripper opening:",
                opening
            )

            if self.stage_steps >= 4:

                self.transition("LIFT")

                goal = self.initial_object.copy()

                goal[2] = self.clearance_z

                return "up", goal

            return "grasp", obj.copy()

        # ====================================================
        # LIFT
        # ====================================================

        if self.stage == "LIFT":

            goal = self.initial_object.copy()

            goal[2] = self.clearance_z

            observed_rise = (
                observed_base[2]
                - self.initial_object[2]
            )

            print(
                "Observed bowl-base elevation (mm):",
                observed_rise * 1000
            )

            if (
                self.stage_steps >= 12
                and observed_rise < 0.015
            ):

                self.fail(
                    "Bowl did not rise with gripper"
                )

                return None, None

            if (
                observed_base[2]
                    >= self.clearance_z - 0.015

                and obj[2]
                    >= self.clearance_z - 0.025
            ):

                self.transition("TRANSPORT")

                goal = self.plate.copy()

                goal[2] = self.clearance_z

                return None, goal

            return "up", goal

        # ====================================================
        # TRANSPORT
        # ====================================================

        if self.stage == "TRANSPORT":

            goal = self.plate.copy()

            goal[2] = self.clearance_z

            horizontal_error = np.linalg.norm(
                obj[:2] - goal[:2]
            )

            vertical_error = abs(
                obj[2] - self.clearance_z
            )

            observed_horizontal_error = (
                np.linalg.norm(
                    observed_base[:2] - goal[:2]
                )
            )

            print(
                "Belief horizontal placement error (mm):",
                horizontal_error * 1000
            )

            print(
                "Observed horizontal placement error (mm):",
                observed_horizontal_error * 1000
            )

            print(
                "Belief clearance-height error (mm):",
                vertical_error * 1000
            )

            if (
                horizontal_error
                    <= self.transport_tolerance

                and observed_horizontal_error
                    <= 0.015

                and vertical_error
                    <= 0.025

                and abs(
                    observed_base[2]
                    - self.clearance_z
                ) <= 0.025
            ):

                self.transition("LOWER")

                goal[2] = self.placement_z

                return None, goal

            return None, goal

        # ====================================================
        # LOWER
        # ====================================================

        if self.stage == "LOWER":

            goal = self.plate.copy()

            goal[2] = self.placement_z

            belief_horizontal_error = np.linalg.norm(
                obj[:2] - goal[:2]
            )

            belief_vertical_error = abs(
                obj[2] - goal[2]
            )

            observed_horizontal_error = np.linalg.norm(
                observed_base[:2] - goal[:2]
            )

            observed_vertical_error = abs(
                observed_base[2] - goal[2]
            )

            print(
                "Belief horizontal error (mm):",
                belief_horizontal_error * 1000
            )

            print(
                "Belief vertical error (mm):",
                belief_vertical_error * 1000
            )

            print(
                "Observed horizontal error (mm):",
                observed_horizontal_error * 1000
            )

            print(
                "Observed vertical error (mm):",
                observed_vertical_error * 1000
            )

            if (
                belief_horizontal_error
                    <= self.placement_tolerance

                and observed_horizontal_error
                    <= self.placement_tolerance

                and belief_vertical_error
                    <= self.vertical_placement_tolerance

                and observed_vertical_error
                    <= self.vertical_placement_tolerance
            ):

                self.transition("RELEASE")

                return "release", goal

            return None, goal

        raise RuntimeError(
            f"Unknown stage: {self.stage}"
        )

    def advance(self):

        self.stage_steps += 1

        limit = self.max_stage_steps.get(
            self.stage
        )

        if (
            limit is not None
            and self.stage_steps >= limit
        ):

            self.fail(
                f"Stage {self.stage} exceeded "
                f"its action budget"
            )


# ============================================================
# COMMAND-LINE CONFIGURATION
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--task-id",
        type=int,
        default=5
    )

    parser.add_argument(
        "--demo-id",
        type=int,
        default=20
    )

    parser.add_argument(
        "--start-frame",
        type=int,
        default=50
    )

    parser.add_argument(
        "--object-name",
        default="akita_black_bowl"
    )

    parser.add_argument(
        "--mode",
        choices=[
            "deterministic",
            "uncertainty",
            "belief"
        ],
        default="belief"
    )

    parser.add_argument(
        "--planner",
        choices=[
            "beam",
            "pomdp"
        ],
        default="beam"
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=180
    )

    parser.add_argument(
        "--horizon",
        type=int,
        default=2
    )

    parser.add_argument(
        "--beam-width",
        type=int,
        default=3
    )

    parser.add_argument(
        "--risk-weight",
        type=float,
        default=0.01
    )

    parser.add_argument(
        "--process-std",
        type=float,
        default=0.005
    )

    parser.add_argument(
        "--observation-std",
        type=float,
        default=0.02
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None
    )

    # ========================================================
    # PREDICTION-ONLY CONFIGURATION
    # ========================================================

    parser.add_argument(
        "--max-prediction-steps",
        type=int,
        default=3
    )

    parser.add_argument(
        "--max-blind-uncertainty",
        type=float,
        default=0.030
    )

    parser.add_argument(
        "--blind-action-scale",
        type=float,
        default=0.2
    )

    # ========================================================
    # ADAPTIVE BELIEF CONFIGURATION
    # ========================================================

    parser.add_argument(
        "--belief-filter",
        choices=[
            "original",
            "adaptive"
        ],
        default="adaptive"
    )

    parser.add_argument(
        "--proprioception-weight",
        type=float,
        default=0.7
    )

    # ========================================================
    # POMDP CONFIGURATION
    # ========================================================

    parser.add_argument(
        "--pomdp-observation-samples",
        type=int,
        default=3
    )

    parser.add_argument(
        "--pomdp-missing-probability",
        type=float,
        default=0.3
    )

    parser.add_argument(
        "--pomdp-max-evaluations",
        type=int,
        default=64
    )

    parser.add_argument(
        "--pomdp-uncertainty-weight",
        type=float,
        default=0.1
    )

    args = parser.parse_args()

    # ========================================================
    # VALIDATION
    # ========================================================

    if (
        not np.isfinite(args.process_std)
        or args.process_std < 0
    ):
        parser.error(
            "Invalid process standard deviation"
        )

    if (
        not np.isfinite(args.observation_std)
        or args.observation_std < 0.005
    ):
        parser.error(
            "--observation-std must be at least 0.005"
        )

    if args.max_prediction_steps < 0:
        parser.error(
            "--max-prediction-steps must be non-negative"
        )

    if (
        not np.isfinite(args.max_blind_uncertainty)
        or args.max_blind_uncertainty <= 0
    ):
        parser.error(
            "Invalid blind uncertainty threshold"
        )

    if not 0 < args.blind_action_scale <= 0.2:
        parser.error(
            "Blind action scale must be in (0, 0.2]"
        )

    if not 0.0 <= args.proprioception_weight <= 1.0:
        parser.error(
            "Invalid proprioception weight"
        )

    if args.steps < 1:
        parser.error(
            "--steps must be positive"
        )

    if not 1 <= args.horizon <= 10:
        parser.error(
            "--horizon must be between 1 and 10"
        )

    if args.beam_width < 1:
        parser.error(
            "--beam-width must be positive"
        )

    if (
        not np.isfinite(args.risk_weight)
        or args.risk_weight < 0
    ):
        parser.error(
            "Invalid risk weight"
        )

    if (
        args.planner == "pomdp"
        and args.mode != "belief"
    ):
        parser.error(
            "POMDP requires --mode belief"
        )

    if args.pomdp_observation_samples < 1:
        parser.error(
            "Invalid POMDP observation sample count"
        )

    if not 0 <= args.pomdp_missing_probability <= 1:
        parser.error(
            "Invalid POMDP missing probability"
        )

    if args.pomdp_max_evaluations < 1:
        parser.error(
            "Invalid POMDP evaluation budget"
        )

    if (
        not np.isfinite(
            args.pomdp_uncertainty_weight
        )
        or args.pomdp_uncertainty_weight < 0
    ):
        parser.error(
            "Invalid POMDP uncertainty weight"
        )

    return args


# ============================================================
# MAIN CLOSED-LOOP EXPERIMENT
# ============================================================

def main():

    args = parse_arguments()

    setup_environment()

    checkpoint, model_args = load_checkpoint(
        args.checkpoint
    )

    simulator = Simulator(args)

    model = None
    belief = None
    stages = None
    goal_world = None

    history = []

    initial_localization = {}

    scene_memory = SceneMemory()

    missing_observation_steps = 0
    prediction_only_steps = 0
    prediction_only_motion_steps = 0
    missing_observation_hold_steps = 0

    consecutive_missing = 0

    task_success = False

    termination_reason = (
        "Action budget exhausted"
    )

    try:

        with tempfile.TemporaryDirectory() as tmp:

            observation_path = (
                Path(tmp) / "observation.npz"
            )

            sample, object_points, observation = (
                simulator.observe(observation_path)
            )

            # =================================================
            # INITIALIZATION
            # =================================================

            observed_base = get_valid_bowl_base(
                observation
            )

            plate_centroid = observation.get(
                "plate_centroid"
            )

            plate_geometry = (
                observation.get("plate_geometry")
                or {}
            )

            if observed_base is None:

                raise RuntimeError(
                    "Initial 3D bowl localization failed"
                )

            if (
                plate_centroid is None
                or not plate_geometry.get(
                    "valid",
                    False
                )
            ):

                raise RuntimeError(
                    "Initial plate localization failed"
                )

            plate_centroid = np.asarray(
                plate_centroid,
                dtype=np.float64
            )

            initial_localization = (
                get_localization_metrics(
                    observation
                )
            )

            stages = ManipulationStages(
                object_centroid=observed_base,
                plate_centroid=plate_centroid,
                object_points=object_points
            )

            if args.mode == "belief":

                belief = ParticleBelief(
                    initial_position=observed_base,
                    num_particles=128,
                    initial_std=0.005,
                    seed=42
                )

            print("\nMANIPULATION INITIALIZED")

            print("-" * 60)

            print("Mode:", args.mode)

            print("Planner:", args.planner)

            print(
                "Belief filter:",
                args.belief_filter
            )

            print(
                "Proprioception weight:",
                args.proprioception_weight
            )

            print(
                "Initial bowl base:",
                observed_base
            )

            print(
                "Initial bowl rim:",
                get_valid_bowl_rim(observation)
            )

            print(
                "Destination plate:",
                plate_centroid
            )

            print(
                "Initial gripper opening:",
                observation["gripper_opening"]
            )

            print(
                "Clearance height:",
                stages.clearance_z
            )

            print(
                "Estimated base placement height:",
                stages.placement_z
            )

            print(
                "Transport tolerance (mm):",
                stages.transport_tolerance * 1000
            )

            print(
                "Horizontal placement tolerance (mm):",
                stages.placement_tolerance * 1000
            )

            print(
                "Vertical placement tolerance (mm):",
                stages.vertical_placement_tolerance * 1000
            )

            print(
                "Max prediction-only steps:",
                args.max_prediction_steps
            )

            print(
                "Max blind uncertainty (mm):",
                args.max_blind_uncertainty * 1000
            )

            print(
                "Blind action scale:",
                args.blind_action_scale
            )

            if args.planner == "pomdp":

                print("\nPOMDP CONFIGURATION")

                print(
                    "Observation samples:",
                    args.pomdp_observation_samples
                )

                print(
                    "Missing observation probability:",
                    args.pomdp_missing_probability
                )

                print(
                    "Max transition evaluations:",
                    args.pomdp_max_evaluations
                )

                print(
                    "Belief uncertainty weight:",
                    args.pomdp_uncertainty_weight
                )

            print_localization_metrics(
                observation
            )

            # =================================================
            # CLOSED-LOOP MANIPULATION
            # =================================================

            for step in range(args.steps):

                print("\n" + "=" * 60)

                print(
                    f"MANIPULATION STEP "
                    f"{step + 1}/{args.steps}"
                )

                print("Mode:", args.mode)
                print("Planner:", args.planner)
                print("Stage:", stages.stage)

                if observation.get("task_success") is True:

                    task_success = True

                    stages.transition("SUCCESS")

                    termination_reason = (
                        "Official LIBERO task success"
                    )

                    break

                observed_base = get_valid_bowl_base(
                    observation
                )

                position_estimate = (
                    belief.mean
                    if belief is not None
                    else observed_base
                )

                observation_index = observation.get(
                    "observation_index",
                    step
                )

                dropout_active = bool(
                    observation.get(
                        "dropout_active",
                        False
                    )
                )

                observation_missing = (
                    observed_base is None
                    or len(object_points) == 0
                    or dropout_active
                )

                print(
                    "Observation index:",
                    observation_index
                )

                print(
                    "Dropout active:",
                    dropout_active
                )

                print(
                    "Visible object points:",
                    len(object_points)
                )

                if belief is not None:

                    print(
                        "Belief bowl base:",
                        belief.mean
                    )

                    print(
                        "Belief uncertainty (mm):",
                        belief.uncertainty * 1000
                    )

                # =============================================
                # UPDATE SCENE MEMORY
                # =============================================

                if observation_missing:

                    consecutive_missing += 1

                    missing_observation_steps += 1

                    scene_memory.mark_missing()

                    print(
                        "Consecutive missing observations:",
                        consecutive_missing
                    )

                else:

                    consecutive_missing = 0

                    if args.mode == "belief":

                        scene_memory.update(
                            sample=sample,
                            object_points=object_points,
                            object_base=observed_base,
                            observation_index=observation_index
                        )

                # =============================================
                # SELECT MANIPULATION STAGE
                # =============================================

                forced_action, goal_world = (
                    stages.select(
                        observation,
                        object_points,
                        position_estimate
                    )
                )

                if stages.stage == "FAILED":

                    termination_reason = (
                        stages.failure_reason
                    )

                    print(
                        "MANIPULATION FAILED:",
                        termination_reason
                    )

                    break

                if stages.stage == "SUCCESS":

                    task_success = True

                    termination_reason = (
                        "Official LIBERO task success"
                    )

                    break

                current_stage = stages.stage

                action_scale = select_action_scale(
                    stage=current_stage,
                    position_estimate=position_estimate,
                    goal_world=goal_world
                )

                # =============================================
                # PREPARE PLANNING INPUT
                # =============================================

                planning_sample = sample

                planning_object_points = object_points

                planning_base = observed_base

                prediction_only = False

                recovery_reason = None

                cached_observation_index = None

                belief_uncertainty_before_action = (
                    float(belief.uncertainty)
                    if belief is not None
                    else None
                )

                if observation_missing:

                    can_recover, recovery_reason = (
                        can_plan_without_observation(
                            belief=belief,
                            scene_memory=scene_memory,
                            stage=current_stage,
                            args=args
                        )
                    )

                    if can_recover:

                        planning_base = np.asarray(
                            belief.mean,
                            dtype=np.float64
                        ).copy()

                        (
                            planning_sample,
                            planning_object_points
                        ) = scene_memory.reconstruct(
                            current_sample=sample,
                            predicted_base=planning_base
                        )

                        prediction_only = True

                        cached_observation_index = (
                            scene_memory.observation_index
                        )

                        forced_action = None

                        action_scale = min(
                            action_scale,
                            args.blind_action_scale
                        )

                        print(
                            "PREDICTION-ONLY PLANNING"
                        )

                        print(
                            "Predicted bowl base:",
                            planning_base
                        )

                    else:

                        forced_action = "hold"

                        print(
                            "Holding during missing observation:",
                            recovery_reason
                        )

                print(
                    "Active stage:",
                    current_stage
                )

                print(
                    "Action scale:",
                    action_scale
                )

                print(
                    "Intermediate base goal:",
                    goal_world
                )

                metrics = {}

                predicted_motion = np.zeros(
                    3,
                    dtype=np.float32
                )

                prediction_available = False

                # =============================================
                # POINTWORLD ACTION EVALUATION
                # =============================================

                if (
                    observation_missing
                    and not prediction_only
                ):

                    action = "hold"

                elif (
                    planning_base is None
                    or len(planning_object_points) == 0
                ):

                    action = "hold"

                else:

                    builder = PointWorldBatchBuilder(
                        observation=planning_sample,
                        args=model_args,
                        device="cuda:0",
                        step_size=0.005,
                        controller_aware=True,
                        action_scale=action_scale
                    )

                    reference = build_reference(
                        builder
                    )

                    if model is None:

                        model = initialize_model(
                            checkpoint,
                            model_args,
                            reference
                        )

                        del checkpoint

                        model.eval()

                    shift = get_coordinate_shift(
                        builder
                    )

                    point_mask = get_object_mask(
                        reference,
                        planning_object_points,
                        shift
                    )

                    print(
                        "Selected model points:",
                        point_mask.sum().item()
                    )

                    if not point_mask.any():

                        action = "hold"

                    else:

                        # =====================================
                        # SELECT BEAM OR POMDP
                        # =====================================

                        (
                            action,
                            predicted_motion,
                            metrics
                        ) = plan_action(
                            model=model,
                            builder=builder,
                            reference=reference,
                            point_mask=point_mask,
                            goal_world=goal_world,
                            shift=shift,
                            belief=belief,
                            args=args,
                            object_center_world=planning_base,
                            forced_action=forced_action,
                            current_stage=current_stage,
                            currently_visible=(
                                not observation_missing
                            )
                        )

                        prediction_available = bool(
                            metrics
                        )

                        # =====================================
                        # BLIND MOTION RESTRICTIONS
                        # =====================================

                        if prediction_only:

                            allowed_actions = (
                                "forward",
                                "backward",
                                "left",
                                "right",
                                "hold"
                            )

                            if action not in allowed_actions:

                                print(
                                    "Rejected blind action:",
                                    action
                                )

                                (
                                    action,
                                    predicted_motion,
                                    metrics
                                ) = plan_action(
                                    model=model,
                                    builder=builder,
                                    reference=reference,
                                    point_mask=point_mask,
                                    goal_world=goal_world,
                                    shift=shift,
                                    belief=belief,
                                    args=args,
                                    object_center_world=planning_base,
                                    forced_action="hold",
                                    current_stage=current_stage,
                                    currently_visible=False
                                )

                                prediction_available = bool(
                                    metrics
                                )

                # =============================================
                # FINAL EXECUTION GUARDS
                # =============================================

                if not np.isfinite(
                    predicted_motion
                ).all():

                    action = "hold"

                    predicted_motion = np.zeros(
                        3,
                        dtype=np.float32
                    )

                    metrics = {}

                    prediction_available = False

                if (
                    observation_missing
                    and action in (
                        "release",
                        "grasp",
                        "down",
                        "up"
                    )
                ):

                    action = "hold"

                    predicted_motion = np.zeros(
                        3,
                        dtype=np.float32
                    )

                    metrics = {}

                    prediction_available = False

                if prediction_only and prediction_available:

                    prediction_only_steps += 1

                    if action != "hold":

                        prediction_only_motion_steps += 1

                if observation_missing and action == "hold":

                    missing_observation_hold_steps += 1

                planner_used = metrics.get(
                    "planner",
                    "none"
                )

                # =============================================
                # EXECUTE ACTION
                # =============================================

                print("\nExecuting:", action)

                print(
                    "Planner used:",
                    planner_used
                )

                print(
                    "Prediction-only:",
                    prediction_only
                )

                print(
                    "Execution scale:",
                    action_scale
                )

                execution = simulator.execute(
                    action=action,
                    action_scale=action_scale
                )

                actual_robot_motion = np.asarray(
                    execution["actual_displacement"],
                    dtype=np.float64
                ).reshape(3)

                print(
                    "Actual robot displacement (mm):",
                    actual_robot_motion * 1000
                )

                print(
                    "Predicted object motion (mm):",
                    predicted_motion * 1000
                )

                print(
                    "Gripper opening:",
                    execution.get("gripper_opening")
                )

                # =============================================
                # ADAPTIVE BELIEF PREDICTION
                # =============================================

                belief_motion = np.asarray(
                    predicted_motion,
                    dtype=np.float32
                ).copy()

                prediction_diagnostics = None
                update_diagnostics = None

                prior_mean = None
                prior_uncertainty = None
                prior_error = None

                grasp_assumed = False

                motion_source = "none"

                adaptive_active = False

                if (
                    action == "hold"
                    and current_stage in (
                        "TRANSPORT",
                        "LOWER"
                    )
                    and np.linalg.norm(
                        actual_robot_motion
                    ) < 0.001
                ):

                    belief_motion[:] = 0.0

                if belief is not None:

                    adaptive_active = (
                        args.belief_filter == "adaptive"
                        and observation_missing
                    )

                    gripper_opening = float(
                        execution.get(
                            "gripper_opening",
                            1.0
                        )
                    )

                    grasp_assumed = (
                        current_stage == "TRANSPORT"

                        and action not in (
                            "release",
                            "grasp"
                        )

                        and np.isfinite(
                            gripper_opening
                        )

                        and gripper_opening < 0.70
                    )

                    if adaptive_active:

                        motion_input = (
                            belief_motion.copy()
                        )

                        weight = (
                            args.proprioception_weight
                        )

                        if (
                            not prediction_available
                            and grasp_assumed
                        ):

                            weight = 1.0

                        belief.predict(
                            displacement=motion_input,
                            process_std=args.process_std,
                            gripper_displacement=(
                                actual_robot_motion
                            ),
                            grasped=grasp_assumed,
                            missing_steps=consecutive_missing,
                            proprioception_weight=weight
                        )

                    else:

                        belief.predict(
                            displacement=belief_motion,
                            process_std=args.process_std
                        )

                    prediction_diagnostics = (
                        copy.deepcopy(
                            belief.last_prediction
                        )
                    )

                    belief_motion = np.asarray(
                        prediction_diagnostics[
                            "fused_motion"
                        ],
                        dtype=np.float64
                    )

                    if prediction_diagnostics[
                        "proprioception_used"
                    ]:

                        if (
                            prediction_diagnostics[
                                "proprioception_weight"
                            ] == 1.0
                        ):

                            motion_source = (
                                "proprioception"
                            )

                        else:

                            motion_source = (
                                "pointworld_proprioception"
                            )

                    else:

                        motion_source = (
                            "pointworld"
                            if prediction_available
                            else "zero_motion"
                        )

                    prior_mean = belief.mean.copy()

                    prior_uncertainty = float(
                        belief.uncertainty
                    )

                    print(
                        "Belief filter:",
                        args.belief_filter
                    )

                    print(
                        "Adaptive prediction active:",
                        adaptive_active
                    )

                    print(
                        "Grasp assumed:",
                        grasp_assumed
                    )

                    print(
                        "Belief motion source:",
                        motion_source
                    )

                    print(
                        "Proprioception used:",
                        prediction_diagnostics[
                            "proprioception_used"
                        ]
                    )

                    print(
                        "Fused object motion (mm):",
                        belief_motion * 1000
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
                        "Motion disagreement (mm):",
                        prediction_diagnostics[
                            "motion_disagreement_norm"
                        ] * 1000
                    )

                    print(
                        "Prior uncertainty (mm):",
                        prior_uncertainty * 1000
                    )

                # =============================================
                # RECEIVE NEXT OBSERVATION
                # =============================================

                (
                    sample,
                    object_points,
                    observation
                ) = simulator.observe(
                    observation_path
                )

                next_base = get_valid_bowl_base(
                    observation
                )

                # =============================================
                # ADAPTIVE BELIEF CORRECTION
                # =============================================

                effective_observation_std = (
                    get_observation_std(
                        observation,
                        args.observation_std
                    )
                )

                measurement_used = False

                observation_recovered = (
                    observation_missing
                    and next_base is not None
                    and effective_observation_std is not None
                )

                recovery_innovation = None

                if (
                    belief is not None
                    and next_base is not None
                    and effective_observation_std is not None
                ):

                    if observation_recovered:

                        recovery_innovation = float(
                            np.linalg.norm(
                                next_base - belief.mean
                            )
                        )

                        print(
                            "OBSERVATION RECOVERED"
                        )

                        print(
                            "Recovery innovation (mm):",
                            recovery_innovation * 1000
                        )

                    recovering = (
                        args.belief_filter == "adaptive"
                        and observation_recovered
                    )

                    belief.update(
                        observation=next_base,
                        observation_std=(
                            effective_observation_std
                        ),
                        recovering=recovering
                    )

                    measurement_used = True

                    update_diagnostics = (
                        copy.deepcopy(
                            belief.last_update
                        )
                    )

                    print(
                        "Effective observation std (mm):",
                        effective_observation_std * 1000
                    )

                    print(
                        "Normalized innovation:",
                        update_diagnostics[
                            "normalized_innovation"
                        ]
                    )

                    print(
                        "Particle recovery used:",
                        update_diagnostics[
                            "recovery_used"
                        ]
                    )

                    print(
                        "Injected particles:",
                        update_diagnostics[
                            "injected_particles"
                        ]
                    )

                elif belief is not None:

                    print(
                        "Prediction-only belief update; "
                        "no measurement available"
                    )

                if (
                    observation_recovered
                    and belief is None
                ):

                    print(
                        "OBSERVATION RECOVERED"
                    )

                # =============================================
                # OBSERVED MOTION
                # =============================================

                measured_distance = None

                measured_horizontal_distance = None

                measured_vertical_distance = None

                actual_object_motion = None

                if next_base is not None:

                    measured_distance = float(
                        np.linalg.norm(
                            next_base - goal_world
                        )
                    )

                    measured_horizontal_distance = float(
                        np.linalg.norm(
                            next_base[:2] - goal_world[:2]
                        )
                    )

                    measured_vertical_distance = float(
                        abs(
                            next_base[2] - goal_world[2]
                        )
                    )

                    if observed_base is not None:

                        actual_object_motion = (
                            next_base - observed_base
                        ).tolist()

                # =============================================
                # GROUND-TRUTH EVALUATION ONLY
                # =============================================

                localization = (
                    get_localization_metrics(
                        observation
                    )
                )

                print_localization_metrics(
                    observation
                )

                true_object_position = observation.get(
                    "true_object_position"
                )

                belief_body_origin_error = None
                belief_vertical_error = None
                belief_3d_error = None

                geometry_vertical_error = None
                geometry_3d_error = None

                if true_object_position is not None:

                    true_position = np.asarray(
                        true_object_position,
                        dtype=np.float64
                    )

                    if prior_mean is not None:

                        prior_error = float(
                            np.linalg.norm(
                                prior_mean
                                - true_position
                            )
                        )

                        print(
                            "Belief prior error (mm):",
                            prior_error * 1000
                        )

                    if next_base is not None:

                        geometry_vertical_error = float(
                            abs(
                                next_base[2]
                                - true_position[2]
                            )
                        )

                        geometry_3d_error = float(
                            np.linalg.norm(
                                next_base
                                - true_position
                            )
                        )

                        print(
                            "3D geometry vertical error (mm):",
                            geometry_vertical_error * 1000
                        )

                        print(
                            "Full 3D localization error (mm):",
                            geometry_3d_error * 1000
                        )

                    if belief is not None:

                        belief_body_origin_error = float(
                            np.linalg.norm(
                                belief.mean[:2]
                                - true_position[:2]
                            )
                        )

                        belief_vertical_error = float(
                            abs(
                                belief.mean[2]
                                - true_position[2]
                            )
                        )

                        belief_3d_error = float(
                            np.linalg.norm(
                                belief.mean
                                - true_position
                            )
                        )

                        print(
                            "Belief horizontal error (mm):",
                            belief_body_origin_error * 1000
                        )

                        print(
                            "Belief vertical error (mm):",
                            belief_vertical_error * 1000
                        )

                        print(
                            "Belief 3D error (mm):",
                            belief_3d_error * 1000
                        )

                task_success = bool(
                    observation.get("task_success")
                    or execution.get("task_success")
                )

                # =============================================
                # EXPERIMENT LOGGING
                # =============================================

                history.append({

                    "step":
                        step + 1,

                    "stage":
                        current_stage,

                    "action":
                        action,

                    "action_scale":
                        action_scale,

                    "forced_action":
                        forced_action,

                    "planner_requested":
                        args.planner,

                    "planner_used":
                        planner_used,

                    "goal_world":
                        goal_world.tolist(),

                    "belief_filter":
                        args.belief_filter,

                    "adaptive_prediction_active":
                        adaptive_active,

                    "planning_observation_index":
                        observation_index,

                    "planning_dropout_active":
                        dropout_active,

                    "planning_observation_missing":
                        observation_missing,

                    "consecutive_missing_observations":
                        consecutive_missing,

                    "prediction_only":
                        prediction_only,

                    "recovery_reason":
                        recovery_reason,

                    "cached_observation_index":
                        cached_observation_index,

                    "planning_base":
                        planning_base.tolist()
                        if planning_base is not None
                        else None,

                    "belief_uncertainty_before_action":
                        belief_uncertainty_before_action,

                    "observation_recovered":
                        observation_recovered,

                    "recovery_innovation":
                        recovery_innovation,

                    "prediction_available":
                        prediction_available,

                    "predicted_object_motion":
                        predicted_motion.tolist(),

                    "belief_prediction_motion":
                        belief_motion.tolist(),

                    "belief_motion_source":
                        motion_source,

                    "actual_robot_motion":
                        actual_robot_motion.tolist(),

                    "grasp_assumed":
                        bool(grasp_assumed),

                    "belief_prediction_diagnostics":
                        prediction_diagnostics,

                    "belief_update_diagnostics":
                        update_diagnostics,

                    "belief_prior_mean":
                        prior_mean.tolist()
                        if prior_mean is not None
                        else None,

                    "belief_prior_uncertainty":
                        prior_uncertainty,

                    "belief_prior_3d_error":
                        prior_error,

                    "belief_error_before_correction":
                        prior_error,

                    "belief_error_after_correction":
                        belief_3d_error,

                    "observed_object_motion":
                        actual_object_motion,

                    "observed_centroid":
                        next_base.tolist()
                        if next_base is not None
                        else None,

                    "observed_base":
                        next_base.tolist()
                        if next_base is not None
                        else None,

                    "observed_goal_distance":
                        measured_distance,

                    "observed_horizontal_goal_distance":
                        measured_horizontal_distance,

                    "observed_vertical_goal_distance":
                        measured_vertical_distance,

                    "measurement_used":
                        measurement_used,

                    "effective_observation_std":
                        effective_observation_std,

                    "visible_points":
                        observation["visible_points"],

                    "gripper_position":
                        observation["gripper_position"],

                    "gripper_opening":
                        observation["gripper_opening"],

                    "belief_mean":
                        belief.mean.tolist()
                        if belief is not None
                        else None,

                    "belief_uncertainty":
                        float(belief.uncertainty)
                        if belief is not None
                        else None,

                    "belief_body_origin_error":
                        belief_body_origin_error,

                    "belief_vertical_error":
                        belief_vertical_error,

                    "belief_3d_error":
                        belief_3d_error,

                    "geometry_vertical_error":
                        geometry_vertical_error,

                    "geometry_3d_error":
                        geometry_3d_error,

                    "planning_metrics":
                        metrics,

                    "execution":
                        execution,

                    "task_success":
                        task_success,

                    **localization
                })

                # =============================================
                # TERMINATION
                # =============================================

                if task_success:

                    stages.transition(
                        "SUCCESS"
                    )

                    termination_reason = (
                        "Official LIBERO task success"
                    )

                    print(
                        "\nMANIPULATION SUCCESSFUL"
                    )

                    break

                if execution["done"]:

                    termination_reason = (
                        "LIBERO episode terminated"
                    )

                    break

                stages.advance()

                if stages.stage == "FAILED":

                    termination_reason = (
                        stages.failure_reason
                    )

                    break

        # =====================================================
        # SAVE EXPERIMENT RESULTS
        # =====================================================

        output_dir = (
            ROOT / "outputs/planning"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        model_tag = (
            "finetuned"
            if args.checkpoint is not None
            else "pretrained"
        )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        corruption = simulator.corruption

        noise_std_mm = float(
            corruption.get(
                "noise_std_mm",
                0.0
            )
        )

        dropout_start = int(
            corruption.get(
                "dropout_start",
                25
            )
        )

        dropout_duration = int(
            corruption.get(
                "dropout_duration",
                0
            )
        )

        corruption_seed = int(
            corruption.get(
                "seed",
                42
            )
        )

        noise_tag = (
            f"_noise{noise_std_mm:g}mm"
            if noise_std_mm > 0
            else ""
        )

        dropout_tag = (
            f"_dropout{dropout_start}x{dropout_duration}"
            if dropout_duration > 0
            else ""
        )

        seed_tag = (
            f"_seed{corruption_seed}"
            if (
                noise_std_mm > 0
                or dropout_duration > 0
            )
            else ""
        )

        filter_tag = (
            f"_{args.belief_filter}"
            if args.mode == "belief"
            else ""
        )

        planner_tag = (
            "_pomdp"
            if args.planner == "pomdp"
            else ""
        )

        output_path = (
            output_dir
            / (
                f"manipulation_geometry3d_{model_tag}"
                f"_{args.mode}"
                f"_task{args.task_id}"
                f"_demo{args.demo_id}"
                f"_frame{args.start_frame}"
                f"{noise_tag}"
                f"{dropout_tag}"
                f"{seed_tag}"
                f"{filter_tag}"
                f"{planner_tag}"
                f"_{timestamp}.json"
            )
        )

        # =====================================================
        # DROPOUT-SPECIFIC METRICS
        # =====================================================

        dropout_history = [

            h for h in history

            if h.get(
                "planning_dropout_active",
                False
            )
        ]

        dropout_prior_errors = [

            h["belief_prior_3d_error"]

            for h in dropout_history

            if h.get(
                "belief_prior_3d_error"
            ) is not None
        ]

        dropout_prior_uncertainties = [

            h["belief_prior_uncertainty"]

            for h in dropout_history

            if h.get(
                "belief_prior_uncertainty"
            ) is not None
        ]

        proprioception_steps = sum(

            bool(
                (
                    h.get(
                        "belief_prediction_diagnostics"
                    ) or {}
                ).get(
                    "proprioception_used",
                    False
                )
            )

            for h in dropout_history
        )

        recovery_steps = sum(

            bool(
                (
                    h.get(
                        "belief_update_diagnostics"
                    ) or {}
                ).get(
                    "recovery_used",
                    False
                )
            )

            for h in history
        )

        peak_dropout_prior_error = (
            max(dropout_prior_errors)
            if dropout_prior_errors
            else None
        )

        mean_dropout_prior_error = (
            float(
                np.mean(dropout_prior_errors)
            )
            if dropout_prior_errors
            else None
        )

        peak_dropout_prior_uncertainty = (
            max(dropout_prior_uncertainties)
            if dropout_prior_uncertainties
            else None
        )

        # =====================================================
        # POMDP-SPECIFIC METRICS
        # =====================================================

        pomdp_history = [

            h for h in history

            if h.get("planner_used")
                == "scenario_pomdp"
        ]

        pomdp_latencies = [

            h["planning_metrics"][
                "planning_latency"
            ]

            for h in pomdp_history

            if h["planning_metrics"].get(
                "planning_latency"
            ) is not None
        ]

        pomdp_evaluations = [

            h["planning_metrics"][
                "transition_evaluations"
            ]

            for h in pomdp_history

            if h["planning_metrics"].get(
                "transition_evaluations"
            ) is not None
        ]

        pomdp_belief_nodes = [

            h["planning_metrics"][
                "belief_nodes"
            ]

            for h in pomdp_history

            if h["planning_metrics"].get(
                "belief_nodes"
            ) is not None
        ]

        pomdp_observation_branches = [

            h["planning_metrics"][
                "observation_branches"
            ]

            for h in pomdp_history

            if h["planning_metrics"].get(
                "observation_branches"
            ) is not None
        ]

        contingent_policy_steps = 0

        for h in pomdp_history:

            policy = h["planning_metrics"].get(
                "observation_policy",
                []
            )

            future_actions = {

                branch["next_action"]

                for branch in policy

                if branch.get(
                    "next_action"
                ) is not None
            }

            if len(future_actions) > 1:

                contingent_policy_steps += 1

        mean_pomdp_latency = (
            float(np.mean(pomdp_latencies))
            if pomdp_latencies
            else None
        )

        mean_pomdp_evaluations = (
            float(np.mean(pomdp_evaluations))
            if pomdp_evaluations
            else None
        )

        mean_pomdp_belief_nodes = (
            float(np.mean(pomdp_belief_nodes))
            if pomdp_belief_nodes
            else None
        )

        mean_pomdp_observation_branches = (
            float(
                np.mean(
                    pomdp_observation_branches
                )
            )
            if pomdp_observation_branches
            else None
        )

        pomdp_dropout_steps = sum(

            bool(
                h.get(
                    "planning_dropout_active",
                    False
                )
            )

            for h in pomdp_history
        )

        # =====================================================
        # FINAL RESULT
        # =====================================================

        result = {

            "configuration":
                vars(args),

            "planner":
                args.planner,

            "belief_filter":
                args.belief_filter,

            "observation_corruption":
                corruption,

            "geometry_aware":
                True,

            "geometry_method":
                "3d_bowl_surface_fit",

            "object_reference":
                "bowl_base",

            "dropout_recovery_enabled":
                args.mode == "belief",

            "task_success":
                task_success,

            "final_stage":
                stages.stage,

            "termination_reason":
                termination_reason,

            "destination_plate":
                stages.plate.tolist(),

            "placement_height":
                stages.placement_z,

            "initial_localization":
                initial_localization,

            "goal_world":
                goal_world.tolist()
                if goal_world is not None
                else None,

            "executed_steps":
                len(history),

            "missing_observation_steps":
                missing_observation_steps,

            "prediction_only_steps":
                prediction_only_steps,

            "prediction_only_motion_steps":
                prediction_only_motion_steps,

            "missing_observation_hold_steps":
                missing_observation_hold_steps,

            "proprioception_steps":
                proprioception_steps,

            "particle_recovery_steps":
                recovery_steps,

            "peak_dropout_prior_error":
                peak_dropout_prior_error,

            "mean_dropout_prior_error":
                mean_dropout_prior_error,

            "peak_dropout_prior_uncertainty":
                peak_dropout_prior_uncertainty,

            "pomdp_steps":
                len(pomdp_history),

            "pomdp_dropout_steps":
                pomdp_dropout_steps,

            "contingent_policy_steps":
                contingent_policy_steps,

            "mean_pomdp_latency":
                mean_pomdp_latency,

            "mean_pomdp_evaluations":
                mean_pomdp_evaluations,

            "mean_pomdp_belief_nodes":
                mean_pomdp_belief_nodes,

            "mean_pomdp_observation_branches":
                mean_pomdp_observation_branches,

            "history":
                history
        }

        with open(output_path, "w") as f:

            json.dump(
                result,
                f,
                indent=2
            )

        # =====================================================
        # FINAL TERMINAL SUMMARY
        # =====================================================

        print("\n" + "=" * 60)

        print(
            "3D GEOMETRY-AWARE MANIPULATION FINISHED"
        )

        print(
            "Mode:",
            args.mode
        )

        print(
            "Planner:",
            args.planner
        )

        print(
            "Belief filter:",
            args.belief_filter
        )

        print(
            "Task success:",
            task_success
        )

        print(
            "Final stage:",
            stages.stage
        )

        print(
            "Termination reason:",
            termination_reason
        )

        print(
            "Executed steps:",
            len(history)
        )

        print(
            "Missing observation steps:",
            missing_observation_steps
        )

        print(
            "Prediction-only steps:",
            prediction_only_steps
        )

        print(
            "Prediction-only motion steps:",
            prediction_only_motion_steps
        )

        print(
            "Missing observation hold steps:",
            missing_observation_hold_steps
        )

        print(
            "Proprioception steps:",
            proprioception_steps
        )

        print(
            "Particle recovery steps:",
            recovery_steps
        )

        if peak_dropout_prior_error is not None:

            print(
                "Peak dropout prior belief error (mm):",
                peak_dropout_prior_error * 1000
            )

        if mean_dropout_prior_error is not None:

            print(
                "Mean dropout prior belief error (mm):",
                mean_dropout_prior_error * 1000
            )

        if peak_dropout_prior_uncertainty is not None:

            print(
                "Peak dropout prior uncertainty (mm):",
                peak_dropout_prior_uncertainty * 1000
            )

        # =====================================================
        # POMDP SUMMARY
        # =====================================================

        if args.planner == "pomdp":

            print("\nPOMDP SUMMARY")

            print("-" * 60)

            print(
                "POMDP steps:",
                len(pomdp_history)
            )

            print(
                "POMDP dropout steps:",
                pomdp_dropout_steps
            )

            print(
                "Contingent policy steps:",
                contingent_policy_steps
            )

            print(
                "Mean POMDP latency (s):",
                mean_pomdp_latency
            )

            print(
                "Mean POMDP evaluations:",
                mean_pomdp_evaluations
            )

            print(
                "Mean explored belief nodes:",
                mean_pomdp_belief_nodes
            )

            print(
                "Mean observation branches:",
                mean_pomdp_observation_branches
            )

        if history:

            final_error = history[-1].get(
                "true_horizontal_error"
            )

            if final_error is not None:

                print(
                    "Final true horizontal error (mm):",
                    final_error * 1000
                )

            print(
                "\nFINAL LOCALIZATION METRICS"
            )

            print_localization_metrics(
                history[-1]
            )

        print(
            "Results:",
            output_path
        )

    finally:

        simulator.close()


if __name__ == "__main__":

    main()