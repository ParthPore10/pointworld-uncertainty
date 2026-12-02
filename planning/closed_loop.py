"""3D geometry-aware closed-loop PointWorld robotic planning."""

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

from planning.batch_builder import (
    PointWorldBatchBuilder
)

from planning.pointworld import PointWorldEvaluator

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
    Path.home()
    / "work/envs/libero/bin/python"
)


# ============================================================
# SIMULATOR COMMUNICATION
# ============================================================

class Simulator:

    def __init__(self, args):

        command = [
            str(LIBERO_PYTHON),
            str(ROOT / "planning/libero_live.py"),
            "--task-id",
            str(args.task_id),
            "--demo-id",
            str(args.demo_id),
            "--start-frame",
            str(args.start_frame)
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

        # Avoid excessive CPU threading during
        # the multi-start geometry optimization.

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

        print("Simulator ready")
        print("Task:", response["task"])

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

        for key in [
            "__key__",
            "__domain__"
        ]:

            sample[key] = str(
                sample[key].item()
            )

        return sample, object_points, response

    def execute(
        self,
        action,
        action_scale=0.5
    ):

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
# GEOMETRY-AWARE OBSERVATION
# ============================================================

def get_valid_bowl_base(observation):
    """Return a valid 3D bowl base measurement."""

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
    """Return the observed geometric rim center."""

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


def get_observation_std(
    observation,
    base_std
):
    """Adjust measurement noise using geometry fit quality."""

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

    # Preliminary noise heuristic.
    # Fit residual is not calibrated pose uncertainty.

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
    """Collect evaluation fields without using them for control."""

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
        "geometry_snapshot"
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

            # Approximate bowl-base translation from
            # predicted displacement of object points.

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

            reference, _ = builder(("hold",))

    return reference


def get_coordinate_shift(builder):
    """Retrieve PointWorld's native coordinate translation."""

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
    """Associate processed scene points with visible object."""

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
# GEOMETRY-CONSISTENT POINTWORLD PLANNING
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
    forced_action=None
):

    initial_scene = reference[
        "scene_flows"
    ][0, 0].clone()

    # Sampled surface centroid.

    surface_centroid = initial_scene[
        point_mask
    ].mean(dim=0)

    # The physical reference is now the bowl base.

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

    # Convert between the observed surface centroid
    # and the fitted bowl-base reference.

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

        # Persistent particles represent bowl bases.
        # Candidate scoring operates on point geometry.
        # Convert only the copied belief.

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

    evaluator = PointWorldEvaluator(
        model=model,
        build_batch=build_checked_batch,
        score=scorer
    )

    # Explicit manipulation primitives.

    if forced_action is not None:

        sequence = (forced_action,)

        evaluation = evaluator(sequence)

        if not evaluation.feasible:

            return (
                "hold",
                np.zeros(3, dtype=np.float32),
                {}
            )

        return (
            forced_action,
            scorer.first_step_motion[sequence],
            scorer.metrics[sequence]
        )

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

    displacement = scorer.first_step_motion[
        sequence
    ]

    return (
        result.first_action,
        displacement,
        scorer.metrics[sequence]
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
# BASE-AWARE MANIPULATION PLANNER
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

        # This represents the estimated bowl base.

        self.initial_object = np.asarray(
            object_centroid,
            dtype=np.float64
        )

        self.plate = np.asarray(
            plate_centroid,
            dtype=np.float64
        )

        # No visible-centroid-to-bottom offset.
        # The estimator already returns a base reference.

        self.object_bottom_offset = 0.0

        self.lift_height = 0.09

        self.grasp_distance = 0.025

        self.transport_tolerance = 0.010

        self.placement_tolerance = 0.008

        self.vertical_placement_tolerance = 0.010

        # Small release clearance above estimated
        # plate surface. This is a preliminary setting.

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

    def select(
        self,
        observation,
        object_points,
        position_estimate
    ):

        if observation.get(
            "task_success"
        ) is True:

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

        # ====================================================
        # RELEASE
        # ====================================================

        # Once release has started, completing it should
        # not depend on seeing the bowl at every step.

        if self.stage == "RELEASE":

            goal = self.plate.copy()

            goal[2] = self.placement_z

            if (
                self.stage_steps >= 4
                and opening >= 0.70
            ):

                # Retract for a limited number of actions,
                # then allow the object to settle.

                if self.stage_steps < 10:

                    return "up", goal

                return "hold", goal

            return "release", goal

        if position_estimate is None:

            self.fail(
                "Object position unavailable"
            )

            return None, None

        obj = np.asarray(
            position_estimate,
            dtype=np.float64
        )

        observed_base = (
            get_valid_bowl_base(observation)
        )

        # ====================================================
        # APPROACH
        # ====================================================

        if self.stage == "APPROACH":

            rim_center = (
                get_valid_bowl_rim(observation)
            )

            if (
                len(object_points) == 0
                or rim_center is None
                or observed_base is None
            ):

                return "hold", obj.copy()

            nearest_distance = np.linalg.norm(
                object_points - gripper,
                axis=1
            ).min()

            # Grasping uses the observed rim rather
            # than the estimated bowl base.

            xy_distance = np.linalg.norm(
                gripper[:2]
                - rim_center[:2]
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
                nearest_distance
                    <= self.grasp_distance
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

            if observed_base is None:

                return "hold", obj.copy()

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

            observed_rise = None

            if observed_base is not None:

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
                and observed_rise is not None
                and observed_rise < 0.015
            ):

                self.fail(
                    "Bowl did not rise with gripper"
                )

                return None, None

            if (
                observed_base is not None
                and observed_base[2] >=
                    self.clearance_z - 0.015
                and obj[2] >=
                    self.clearance_z - 0.025
            ):

                self.transition("TRANSPORT")

                goal = self.plate.copy()

                goal[2] = self.clearance_z

                return None, goal

            if observed_base is None:

                return "hold", goal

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
                if observed_base is not None
                else np.inf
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

            # Require agreement with a current observation
            # before entering the lowering stage.

            if (
                horizontal_error
                    <= self.transport_tolerance
                and observed_horizontal_error <= 0.015
                and vertical_error <= 0.025
                and observed_base is not None
                and abs(
                    observed_base[2] - self.clearance_z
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

            observed_horizontal_error = (
                np.linalg.norm(
                    observed_base[:2] - goal[:2]
                )
                if observed_base is not None
                else np.inf
            )

            observed_vertical_error = (
                abs(
                    observed_base[2] - goal[2]
                )
                if observed_base is not None
                else np.inf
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

            # Do not release based solely on belief.
            # A current valid 3D observation must agree.

            if (
                observed_base is not None
                and belief_horizontal_error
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
# MAIN CLOSED-LOOP EXPERIMENT
# ============================================================

def main():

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

    args = parser.parse_args()

    if args.observation_std < 0.005:

        parser.error(
            "--observation-std must be at least 0.005"
        )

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

    task_success = False

    termination_reason = (
        "Action budget exhausted"
    )

    try:

        with tempfile.TemporaryDirectory() as tmp:

            observation_path = (
                Path(tmp)
                / "observation.npz"
            )

            sample, object_points, observation = (
                simulator.observe(
                    observation_path
                )
            )

            # ================================================
            # INITIALIZE 3D GEOMETRY-AWARE MANIPULATION
            # ================================================

            observed_base = (
                get_valid_bowl_base(observation)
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
                "Action scales:",
                {
                    "coarse": COARSE_SCALE,
                    "fine": FINE_SCALE,
                    "precision": PRECISION_SCALE
                }
            )

            print_localization_metrics(
                observation
            )

            # ================================================
            # CLOSED-LOOP MANIPULATION
            # ================================================

            for step in range(args.steps):

                print("\n" + "=" * 60)

                print(
                    f"MANIPULATION STEP "
                    f"{step + 1}/{args.steps}"
                )

                print("Mode:", args.mode)

                print("Stage:", stages.stage)

                if observation.get(
                    "task_success"
                ) is True:

                    task_success = True

                    stages.transition("SUCCESS")

                    termination_reason = (
                        "Official LIBERO task success"
                    )

                    break

                observed_base = (
                    get_valid_bowl_base(observation)
                )

                position_estimate = (
                    belief.mean
                    if belief is not None
                    else observed_base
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

                print(
                    "Visible object points:",
                    len(object_points)
                )

                # ============================================
                # SELECT MANIPULATION STAGE
                # ============================================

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

                # ============================================
                # ADAPTIVE ACTION SCALE
                # ============================================

                action_scale = select_action_scale(
                    stage=current_stage,
                    position_estimate=position_estimate,
                    goal_world=goal_world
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

                if position_estimate is not None:

                    print(
                        "Estimated goal distance (mm):",
                        np.linalg.norm(
                            position_estimate
                            - goal_world
                        ) * 1000
                    )

                metrics = {}

                predicted_motion = np.zeros(
                    3,
                    dtype=np.float32
                )

                prediction_available = False

                # ============================================
                # POINTWORLD ACTION EVALUATION
                # ============================================

                if (
                    len(object_points) == 0
                    or observed_base is None
                ):

                    # Invalid geometry is treated as
                    # a missing measurement, never replaced
                    # with a biased visible centroid.

                    if (
                        current_stage == "RELEASE"
                        and forced_action is not None
                    ):

                        action = forced_action

                        print(
                            "Completing release without "
                            "a current bowl measurement"
                        )

                    else:

                        action = "hold"

                        print(
                            "3D bowl localization unavailable; "
                            "holding"
                        )

                else:

                    builder = PointWorldBatchBuilder(
                        observation=sample,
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
                        object_points,
                        shift
                    )

                    print(
                        "Selected model points:",
                        point_mask.sum().item()
                    )

                    if not point_mask.any():

                        action = (
                            forced_action
                            if (
                                current_stage == "RELEASE"
                                and forced_action is not None
                            )
                            else "hold"
                        )

                    else:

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
                            object_center_world=observed_base,
                            forced_action=forced_action
                        )

                        prediction_available = bool(
                            metrics
                        )

                # ============================================
                # EXECUTE SCALED ACTION
                # ============================================

                print("\nExecuting:", action)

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
                )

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
                    execution.get(
                        "gripper_opening"
                    )
                )

                # ============================================
                # BELIEF PREDICTION
                # ============================================

                belief_motion = np.asarray(
                    predicted_motion,
                    dtype=np.float32
                ).copy()

                # Existing stationary-hold consistency
                # heuristic from Experiment 3.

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

                    belief.predict(
                        displacement=belief_motion,
                        process_std=args.process_std
                    )

                # ============================================
                # RECEIVE NEXT OBSERVATION
                # ============================================

                (
                    sample,
                    object_points,
                    observation
                ) = simulator.observe(
                    observation_path
                )

                next_base = (
                    get_valid_bowl_base(observation)
                )

                # ============================================
                # GEOMETRY-AWARE BELIEF CORRECTION
                # ============================================

                effective_observation_std = (
                    get_observation_std(
                        observation,
                        args.observation_std
                    )
                )

                measurement_used = False

                if (
                    belief is not None
                    and next_base is not None
                    and effective_observation_std
                        is not None
                ):

                    belief.update(
                        observation=next_base,
                        observation_std=(
                            effective_observation_std
                        )
                    )

                    measurement_used = True

                    print(
                        "Effective observation std (mm):",
                        effective_observation_std * 1000
                    )

                elif belief is not None:

                    print(
                        "Invalid 3D measurement; "
                        "prediction-only belief"
                    )

                # ============================================
                # OBSERVED MOTION AND GOAL DISTANCE
                # ============================================

                measured_distance = None

                measured_horizontal_distance = None

                measured_vertical_distance = None

                actual_object_motion = None

                if next_base is not None:

                    measured_distance = float(
                        np.linalg.norm(
                            next_base
                            - goal_world
                        )
                    )

                    measured_horizontal_distance = float(
                        np.linalg.norm(
                            next_base[:2]
                            - goal_world[:2]
                        )
                    )

                    measured_vertical_distance = float(
                        abs(
                            next_base[2]
                            - goal_world[2]
                        )
                    )

                    if observed_base is not None:

                        actual_object_motion = (
                            next_base
                            - observed_base
                        ).tolist()

                # ============================================
                # GROUND-TRUTH EVALUATION ONLY
                # ============================================

                localization = (
                    get_localization_metrics(
                        observation
                    )
                )

                print_localization_metrics(
                    observation
                )

                true_object_position = (
                    observation.get(
                        "true_object_position"
                    )
                )

                belief_body_origin_error = None

                belief_vertical_error = None

                geometry_vertical_error = None

                geometry_3d_error = None

                if true_object_position is not None:

                    true_position = np.asarray(
                        true_object_position,
                        dtype=np.float64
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

                        print(
                            "Belief horizontal error (mm):",
                            belief_body_origin_error * 1000
                        )

                        print(
                            "Belief vertical error (mm):",
                            belief_vertical_error * 1000
                        )

                # Simulator ground-truth position and
                # orientation are never passed to the
                # action planner or belief update.

                task_success = bool(
                    observation.get("task_success")
                    or execution.get("task_success")
                )

                # ============================================
                # EXPERIMENT LOGGING
                # ============================================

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

                    "goal_world":
                        goal_world.tolist(),

                    "prediction_available":
                        prediction_available,

                    "predicted_object_motion":
                        predicted_motion.tolist(),

                    "belief_prediction_motion":
                        belief_motion.tolist(),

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

                # ============================================
                # OFFICIAL TASK SUCCESS
                # ============================================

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

        # ====================================================
        # SAVE EXPERIMENT RESULTS
        # ====================================================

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

        output_path = (
            output_dir
            / (
                f"manipulation_geometry3d_{model_tag}"
                f"_{args.mode}"
                f"_task{args.task_id}"
                f"_demo{args.demo_id}"
                f"_frame{args.start_frame}"
                f"_{timestamp}.json"
            )
        )

        with open(output_path, "w") as f:

            json.dump(
                {
                    "configuration":
                        vars(args),

                    "geometry_aware":
                        True,

                    "geometry_method":
                        "3d_bowl_surface_fit",

                    "object_reference":
                        "bowl_base",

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

                    "history":
                        history
                },
                f,
                indent=2
            )

        print("\n" + "=" * 60)

        print(
            "3D GEOMETRY-AWARE MANIPULATION FINISHED"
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

        if history:

            final_error = history[-1].get(
                "true_horizontal_error"
            )

            if final_error is not None:

                print(
                    "Final true horizontal error (mm):",
                    final_error * 1000
                )

            print("\nFINAL LOCALIZATION METRICS")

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