"""Persistent Isaac simulator for uncertainty-aware PointWorld."""

from scene import (
    IsaacPointWorldScene,
    simulation_app,
    app_utils
)

import sys
import json
import traceback
import numpy as np

from pathlib import Path

from isaacsim.core.simulation_manager import (
    SimulationManager
)

from isaacsim.robot_motion.examples.manipulation import (
    PickPlacePhase
)

from pick_place_demo import (
    create_controller,
    create_goal,
    PHYSICS_DT,
    OBJECT_PATH
)

from observation_adapter import (
    IsaacObservationAdapter
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs/isaac/live"


# ============================================================
# CONFIGURATION
# ============================================================

CUBE_SIZE = 0.0515

MIN_VISIBLE_POINTS = 10

MIN_LIFT_HEIGHT = 0.05

FRAMES_PER_GRASP_STEP = 6

CLUSTER_RADIUS = 0.012

INITIAL_WORKSPACE_MIN = np.array(
    [0.15, -0.30, 0.015],
    dtype=np.float32
)

INITIAL_WORKSPACE_MAX = np.array(
    [0.75, 0.30, 0.080],
    dtype=np.float32
)


# ============================================================
# PERSISTENT ISAAC SIMULATOR
# ============================================================

class LiveIsaac:

    def __init__(self):

        self.scene = IsaacPointWorldScene()

        self.scene.setup()

        self.scenario = self.scene.scenario

        self.scenario.initialize_world_binding()

        self.scenario.sync_world()

        self.adapter = IsaacObservationAdapter(
            self.scene
        )

        self.adapter.setup()

        self.controller = None

        self.goal = None

        self.controller_time = 0.0

        self.obstacle_disabled = False

        self.grasp_complete = False

        self.initial_object_center = None

        self.target_position = None

        self.step_index = 0

        self.initial_gripper_position = None

        self.grasp_start_position = None

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )


    # ========================================================
    # PHYSICS
    # ========================================================

    def step_physics(self):

        for _ in range(120):

            if not simulation_app.is_running():

                raise RuntimeError(
                    "Isaac simulation stopped."
                )

            self.scene.step()

            if (
                app_utils.is_playing()
                and SimulationManager.is_simulating()
            ):

                return

        raise RuntimeError(
            "Physics is not advancing."
        )


    # ========================================================
    # SPATIAL CLUSTERING
    # ========================================================

    @staticmethod
    def cluster_points(points, radius=CLUSTER_RADIUS):
        """Group nearby scene points into connected components."""

        from scipy.spatial import cKDTree

        points = np.asarray(
            points,
            dtype=np.float32
        ).reshape(-1, 3)

        if len(points) == 0:

            return []

        tree = cKDTree(points)

        visited = np.zeros(
            len(points),
            dtype=bool
        )

        clusters = []

        for index in range(len(points)):

            if visited[index]:

                continue

            queue = [index]

            visited[index] = True

            cluster_indices = []

            while queue:

                current = queue.pop()

                cluster_indices.append(
                    current
                )

                neighbors = tree.query_ball_point(

                    points[current],

                    r=radius
                )

                for neighbor in neighbors:

                    if not visited[neighbor]:

                        visited[neighbor] = True

                        queue.append(neighbor)

            if len(cluster_indices) >= MIN_VISIBLE_POINTS:

                clusters.append(

                    points[cluster_indices]
                )

        return clusters


    # ========================================================
    # OBJECT PERCEPTION
    # ========================================================

    @staticmethod
    def detect_object(sample, initial=False):
        """
        Detect the blue cube using RGB-D scene geometry.

        Ground-truth simulator object positions are not used.
        """

        points = sample[
            "camera_0_scene_flows"
        ][0]

        colors = sample[
            "camera_0_scene_colors"
        ][0].astype(np.float32)

        red = colors[:, 0]

        green = colors[:, 1]

        blue = colors[:, 2]

        # ====================================================
        # COLOR SEGMENTATION
        # ====================================================

        blue_mask = (

            (blue > 70)

            & (blue > 1.5 * red)

            & (blue > 1.5 * green)

            & (blue - red > 40)

            & (blue - green > 40)
        )

        raw_blue_count = int(
            blue_mask.sum()
        )

        # ====================================================
        # INITIAL WORKSPACE FILTERING
        # ====================================================

        # Apply this constraint only before grasp acquisition.
        # During lifting and transport, the cube may be above
        # the initial ground-level workspace.

        if initial:

            workspace_mask = np.all(

                (points >= INITIAL_WORKSPACE_MIN)

                &

                (points <= INITIAL_WORKSPACE_MAX),

                axis=1
            )

            blue_mask &= workspace_mask

        # Reject invalid numerical coordinates.

        blue_mask &= np.isfinite(
            points
        ).all(axis=1)

        candidates = points[
            blue_mask
        ].astype(np.float32)

        print("\nOBJECT SEGMENTATION")

        print("-" * 60)

        print("Initial localization:", initial)

        print("Total scene points:", len(points))

        print("Raw blue candidates:", raw_blue_count)

        print(
            "Filtered blue candidates:",
            len(candidates)
        )

        if len(candidates) < MIN_VISIBLE_POINTS:

            print(
                "Insufficient visible object points."
            )

            return None, np.empty(
                (0, 3),
                dtype=np.float32
            )

        # ====================================================
        # SPATIAL CLUSTERING
        # ====================================================

        clusters = LiveIsaac.cluster_points(
            candidates
        )

        print(
            "Candidate clusters:",
            len(clusters)
        )

        # ====================================================
        # GEOMETRIC VALIDATION
        # ====================================================

        valid_clusters = []

        for index, cluster in enumerate(clusters):

            extent = np.ptp(
                cluster,
                axis=0
            )

            print(
                f"Cluster {index}:",
                len(cluster),
                "points"
            )

            print(
                "Extent (mm):",
                extent * 1000
            )

            # Reject clusters that are too large
            # to represent the target cube.

            if np.any(
                extent > CUBE_SIZE * 1.5
            ):

                print(
                    "Rejected: excessive spatial extent"
                )

                continue

            if initial:

                # The initially visible cube should
                # contain a meaningful horizontal surface.

                if min(extent[:2]) < 0.020:

                    print(
                        "Rejected: insufficient "
                        "horizontal extent"
                    )

                    continue

            valid_clusters.append(cluster)

        if not valid_clusters:

            print(
                "No geometrically valid cube detected."
            )

            return None, np.empty(
                (0, 3),
                dtype=np.float32
            )

        if len(valid_clusters) > 1:

            print(
                "Ambiguous cube detection."
            )

            print(
                "Valid clusters:",
                len(valid_clusters)
            )

            # Reject ambiguous measurements instead
            # of initializing an incorrect belief.

            return None, np.empty(
                (0, 3),
                dtype=np.float32
            )

        object_points = valid_clusters[0]

        # ====================================================
        # GEOMETRY-AWARE CENTER ESTIMATION
        # ====================================================

        minimum = object_points.min(axis=0)

        maximum = object_points.max(axis=0)

        extent = maximum - minimum

        center = (
            minimum + maximum
        ) / 2.0

        # A top-down camera usually observes the top surface
        # of an upright cube, rather than its physical center.

        if initial and extent[2] < CUBE_SIZE * 0.3:

            center[2] = (

                maximum[2]

                - CUBE_SIZE / 2.0
            )

        if not np.isfinite(center).all():

            return None, np.empty(
                (0, 3),
                dtype=np.float32
            )

        print("\nCUBE LOCALIZATION")

        print(
            "Selected cube points:",
            len(object_points)
        )

        print(
            "Bounding box minimum:",
            minimum
        )

        print(
            "Bounding box maximum:",
            maximum
        )

        print(
            "Bounding box extent (mm):",
            extent * 1000
        )

        print(
            "Estimated cube center:",
            center
        )

        return (

            center.astype(np.float64),

            object_points.astype(np.float32)
        )


    # ========================================================
    # ROBOT STATE
    # ========================================================

    def get_robot_state(self):

        state = self.adapter.extract_robot_state()

        return {

            "gripper_position":
                state["pose"][:3].tolist(),

            "gripper_pose":
                state["pose"].tolist(),

            "gripper_opening":
                float(state["opening"]),

            "finger_positions":
                state["finger_positions"].tolist()
        }


    # ========================================================
    # GROUND TRUTH — EVALUATION ONLY
    # ========================================================

    def get_evaluation_state(self):

        object_position = np.asarray(

            self.scene.get_object_state()[
                "position"
            ],

            dtype=np.float64

        ).reshape(3)

        return {

            "true_object_position":
                object_position.tolist()
        }


    # ========================================================
    # OBSERVATION
    # ========================================================

    def observe(self, path):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        sample = self.adapter.observe(
            path
        )

        # Initial localization uses ground-level workspace
        # constraints. Subsequent observations do not.

        center, object_points = (

            self.detect_object(

                sample,

                initial=self.controller is None
            )
        )

        visible = center is not None

        sample["observed_object_points"] = (
            object_points
        )

        np.savez_compressed(

            path,

            **sample
        )

        robot_state = self.get_robot_state()

        result = {

            "observation_index":
                self.step_index,

            "object_visible":
                bool(visible),

            "object_centroid":
                center.tolist()
                if visible
                else None,

            "visible_points":
                int(len(object_points)),

            "dropout_active":
                False,

            "grasp_complete":
                self.grasp_complete,

            "controller_phase":
                str(self.controller.phase)
                if self.controller is not None
                else "INITIAL",

            **robot_state
        }

        # Ground truth is separate from the model sample
        # and must not be consumed by the planner.

        evaluation = self.get_evaluation_state()

        result["evaluation"] = evaluation

        # ====================================================
        # EVALUATION DIAGNOSTICS
        # ====================================================

        if visible:

            true_position = np.asarray(

                evaluation["true_object_position"],

                dtype=np.float64
            )

            localization_error = float(

                np.linalg.norm(

                    center - true_position
                )
            )

            result["evaluation"][
                "localization_error_m"
            ] = localization_error

            print(

                "Localization error (mm):",

                localization_error * 1000
            )

        else:

            result["evaluation"][
                "localization_error_m"
            ] = None

        print(
            f"\nOBSERVATION {self.step_index}"
        )

        print("Object visible:", visible)

        print(
            "Visible object points:",
            len(object_points)
        )

        print(
            "Observed object center:",
            center
        )

        return result


    # ========================================================
    # INITIALIZE GRASP CONTROLLER
    # ========================================================

    def initialize_grasp(
        self,
        observed_position
    ):

        if self.controller is not None:

            raise RuntimeError(
                "Grasp controller already initialized."
            )

        position = np.asarray(

            observed_position,

            dtype=np.float32

        ).reshape(3)

        if not np.isfinite(position).all():

            raise ValueError(
                "Invalid observed object position."
            )

        self.initial_object_center = (
            position.copy()
        )

        self.target_position = (
            position.copy()
        )

        # Desired transport destination.
        # This is relative to the visually estimated
        # initial object position.

        self.target_position[1] += 0.20

        self.controller = create_controller(
            self.scenario
        )

        self.goal = create_goal(

            self.initial_object_center,

            self.target_position
        )

        estimated = (
            self.scenario.read_robot_state()
        )

        if not self.controller.reset(

            estimated,

            self.goal,

            t=self.controller_time
        ):

            raise RuntimeError(

                self.controller.failure_reason

                or "Grasp controller reset failed."
            )

        self.initial_gripper_position = (

            np.asarray(

                self.get_robot_state()[
                    "gripper_position"
                ],

                dtype=np.float64
            )
        )

        print("\nGRASP CONTROLLER INITIALIZED")

        print(
            "Observed pick position:",
            self.initial_object_center
        )

        print(
            "Target position:",
            self.target_position
        )

        return {

            "initialized": True,

            "pick_position":
                position.tolist(),

            "target_position":
                self.target_position.tolist()
        }


    # ========================================================
    # INCREMENTAL GRASP ACQUISITION
    # ========================================================

    def grasp_step(self):

        if self.controller is None:

            raise RuntimeError(
                "Initialize grasp first."
            )

        if self.grasp_complete:

            raise RuntimeError(
                "Grasp acquisition already completed."
            )

        before = self.get_robot_state()

        previous_position = np.asarray(

            before["gripper_position"],

            dtype=np.float64
        )

        executed_frames = 0

        for _ in range(
            FRAMES_PER_GRASP_STEP
        ):

            self.step_physics()

            executed_frames += 1

            self.controller_time += PHYSICS_DT

            self.scenario.sync_world()

            previous_phase = (
                self.controller.phase
            )

            state = self.get_robot_state()

            gripper_position = np.asarray(

                state["gripper_position"],

                dtype=np.float64
            )

            # =================================================
            # INTERCEPT BEFORE SCRIPTED TRANSPORT
            # =================================================

            # Stop based on measured robot displacement.
            # Ground-truth cube position is not consulted.

            if (

                previous_phase == PickPlacePhase.LIFT

                and self.grasp_start_position
                    is not None
            ):

                lift = float(

                    gripper_position[2]

                    - self.grasp_start_position[2]
                )

                print(

                    "Gripper lift (mm):",

                    lift * 1000
                )

                if lift >= MIN_LIFT_HEIGHT:

                    self.grasp_complete = True

                    print(
                        "\nGRASP ACQUISITION COMPLETE"
                    )

                    print(
                        "Scripted transport intercepted."
                    )

                    break

            # =================================================
            # NATIVE GRASP CONTROLLER
            # =================================================

            estimated = (
                self.scenario.read_robot_state()
            )

            desired = self.controller.forward(

                estimated,

                self.goal,

                self.controller_time
            )

            if desired is None:

                raise RuntimeError(

                    self.controller.failure_reason

                    or "Grasp controller failed."
                )

            phase = self.controller.phase

            # Explicitly allow only the four grasp phases.
            # Do not apply any scripted transport command.

            allowed_phases = (

                PickPlacePhase.APPROACH_PICK,

                PickPlacePhase.DESCEND_PICK,

                PickPlacePhase.GRASP,

                PickPlacePhase.LIFT
            )

            if phase not in allowed_phases:

                raise RuntimeError(

                    f"Unexpected scripted phase: {phase}"
                )

            if phase != previous_phase:

                print(

                    f"\nPHASE: "
                    f"{previous_phase} -> {phase}"
                )

                if phase == PickPlacePhase.DESCEND_PICK:

                    # Disable the cube only as a planning
                    # obstacle. Physical collisions remain.

                    self.scenario.set_planning_obstacles_enabled(

                        (OBJECT_PATH,),

                        False
                    )

                    self.obstacle_disabled = True

                if phase == PickPlacePhase.LIFT:

                    self.grasp_start_position = (

                        gripper_position.copy()
                    )

            self.scenario.apply_robot_state(
                desired
            )

            if self.controller.failed:

                raise RuntimeError(

                    self.controller.failure_reason

                    or "Grasp controller failed."
                )

        self.step_index += 1

        after = self.get_robot_state()

        actual_displacement = (

            np.asarray(

                after["gripper_position"],

                dtype=np.float64
            )

            - previous_position
        )

        phase = self.controller.phase

        opening = after[
            "gripper_opening"
        ]

        # Provisional grasp assumption based on
        # manipulation phase and finger opening.

        grasp_assumed = (

            phase == PickPlacePhase.LIFT

            and 0.10 < opening < 0.95
        )

        print("\nGRASP STEP RESULTS")

        print(
            "Phase:",
            phase
        )

        print(
            "Robot displacement (mm):",
            actual_displacement * 1000
        )

        print(
            "Gripper opening:",
            opening
        )

        print(
            "Grasp assumed:",
            grasp_assumed
        )

        print(
            "Grasp complete:",
            self.grasp_complete
        )

        return {

            "actual_displacement":
                actual_displacement.tolist(),

            "executed_frames":
                executed_frames,

            "controller_phase":
                str(phase),

            "grasp_assumed":
                bool(grasp_assumed),

            "grasp_complete":
                self.grasp_complete,

            **after,

            "evaluation":
                self.get_evaluation_state()
        }


    # ========================================================
    # TRANSPORT EXECUTION
    # ========================================================

    def execute(
        self,
        action,
        action_scale=0.5
    ):

        # The PointWorld-driven Cartesian controller
        # will be connected in the next implementation.
        #
        # No scripted transport fallback is allowed.

        raise NotImplementedError(

            "PointWorld transport controller "

            "has not been connected yet."
        )


    # ========================================================
    # CLEANUP
    # ========================================================

    def close(self):

        try:

            if self.obstacle_disabled:

                self.scenario.set_planning_obstacles_enabled(

                    (OBJECT_PATH,),

                    True
                )

                self.obstacle_disabled = False

        finally:

            self.scene.close()


# ============================================================
# JSON COMMUNICATION PROTOCOL
# ============================================================

def main():

    simulator = None

    def respond(message):

        print(

            "PW_JSON:" + json.dumps(

                message,

                allow_nan=False
            ),

            flush=True
        )

    try:

        simulator = LiveIsaac()

        respond({

            "status": "ready",

            "task":
                "Isaac uncertainty-aware cube transport"
        })

        # Keep the simulator alive while the external
        # PointWorld process issues commands.

        for line in sys.stdin:

            try:

                line = line.strip()

                if not line:

                    continue

                request = json.loads(line)

                operation = request["operation"]

                # =============================================
                # CAPTURE OBSERVATION
                # =============================================

                if operation == "observe":

                    result = simulator.observe(

                        request["path"]
                    )

                # =============================================
                # INITIALIZE GRASP
                # =============================================

                elif operation == "initialize_grasp":

                    result = simulator.initialize_grasp(

                        request["position"]
                    )

                # =============================================
                # ADVANCE GRASP CONTROLLER
                # =============================================

                elif operation == "grasp_step":

                    result = simulator.grasp_step()

                # =============================================
                # EXECUTE SELECTED ACTION
                # =============================================

                elif operation == "execute":

                    result = simulator.execute(

                        request["action"],

                        request.get(

                            "action_scale",

                            0.5
                        )
                    )

                # =============================================
                # CLOSE SIMULATION
                # =============================================

                elif operation == "close":

                    respond({

                        "status": "closed"
                    })

                    break

                else:

                    raise ValueError(

                        f"Unknown operation: {operation}"
                    )

                respond({

                    "status": "ok",

                    **result
                })

            except Exception as exc:

                print(

                    "\nSIMULATOR REQUEST FAILED",

                    flush=True
                )

                traceback.print_exc(
                    file=sys.stdout
                )

                sys.stdout.flush()

                respond({

                    "status": "error",

                    "message": repr(exc)
                })

                break

    except Exception as exc:

        print(

            "\nSIMULATOR INITIALIZATION FAILED",

            flush=True
        )

        traceback.print_exc(
            file=sys.stdout
        )

        sys.stdout.flush()

        respond({

            "status": "error",

            "message": repr(exc)
        })

    finally:

        if simulator is not None:

            simulator.close()


if __name__ == "__main__":

    main()