"""Controller-aware manipulation primitives for PointWorld."""

import numpy as np


ACTION_DIRECTIONS = {
    "forward":  (1, 0, 0),
    "backward": (-1, 0, 0),
    "left":     (0, 1, 0),
    "right":    (0, -1, 0),
    "up":       (0, 0, 1),
    "down":     (0, 0, -1),
    "hold":     (0, 0, 0),
    "grasp":    (0, 0, 0),
    "release":  (0, 0, 0)
}


ACTION_DISPLACEMENTS = {
    "forward":  ( 0.002567,  0.002247, -0.001673),
    "backward": (-0.011219,  0.002846,  0.001326),
    "left":     (-0.004147,  0.008515, -0.000156),
    "right":    (-0.004899, -0.004467, -0.000230),
    "up":       (-0.006277,  0.002934,  0.007479),
    "down":     (-0.001759,  0.000926, -0.007121),
    "hold":     (0, 0, 0),
    "grasp":    (0.0, 0.0, 0.0),
    "release":  (0.0, 0.0, 0.0)
}


BASE_ACTION_SCALE = 0.5

COARSE_SCALE = 0.5
FINE_SCALE = 0.2
PRECISION_SCALE = 0.1


PALM_POINTS = slice(0, 512)
FINGER_1_POINTS = slice(512, 768)
FINGER_2_POINTS = slice(768, 1024)

MAX_GRIPPER_WIDTH = 0.08

OPENING_STEP = 0.15


def propose_actions(prefix):
    """Return Cartesian candidate actions."""

    return tuple(
        action
        for action in ACTION_DIRECTIONS
        if action not in ("grasp", "release")
    )


def get_finger_axis(points):
    """Estimate the closing axis from finger geometry."""

    finger_1_center = points[
        FINGER_1_POINTS
    ].mean(axis=0)

    finger_2_center = points[
        FINGER_2_POINTS
    ].mean(axis=0)

    axis = finger_2_center - finger_1_center

    norm = np.linalg.norm(axis)

    if norm < 1e-8:
        raise ValueError(
            "Cannot determine finger movement axis"
        )

    return axis / norm


def get_action_displacement(
    action,
    step_size=0.005,
    controller_aware=False,
    action_scale=0.5
):
    """Estimate displacement at the requested controller scale."""

    if action not in ACTION_DIRECTIONS:

        raise ValueError(
            f"Unknown action: {action}"
        )

    action_scale = float(action_scale)

    if not 0.0 < action_scale <= BASE_ACTION_SCALE:

        raise ValueError(
            f"Invalid action scale: {action_scale}"
        )

    scale_ratio = (
        action_scale / BASE_ACTION_SCALE
    )

    if action in ("hold", "grasp", "release"):

        return np.zeros(
            3,
            dtype=np.float32
        )

    if controller_aware:

        delta = np.asarray(
            ACTION_DISPLACEMENTS[action],
            dtype=np.float32
        )

        return delta * scale_ratio

    direction = np.asarray(
        ACTION_DIRECTIONS[action],
        dtype=np.float32
    )

    return (
        step_size
        * direction
        * scale_ratio
    )


def build_robot_trajectory(
    initial_points,
    initial_normals,
    initial_colors,
    initial_pose,
    initial_opening,
    prefix,
    step_size=0.005,
    horizon=10,
    controller_aware=False,
    action_scale=0.5
):
    """Construct scale-aware robot and gripper trajectories."""

    if not 1 <= len(prefix) <= horizon:

        raise ValueError(
            "Invalid action prefix length"
        )

    action_scale = float(action_scale)

    if not 0.0 < action_scale <= BASE_ACTION_SCALE:

        raise ValueError(
            f"Invalid action scale: {action_scale}"
        )

    initial_points = np.asarray(
        initial_points,
        dtype=np.float32
    )

    initial_normals = np.asarray(
        initial_normals,
        dtype=np.float32
    )

    initial_pose = np.asarray(
        initial_pose,
        dtype=np.float32
    )

    initial_opening = float(
        np.clip(initial_opening, 0.0, 1.0)
    )

    total_frames = horizon + 1

    # ========================================================
    # CARTESIAN TRAJECTORY
    # ========================================================

    displacements = np.zeros(
        (total_frames, 3),
        dtype=np.float32
    )

    # ========================================================
    # GRIPPER OPENING TRAJECTORY
    # ========================================================

    openings = np.full(
        (total_frames, 1),
        initial_opening,
        dtype=np.float32
    )

    for t, action in enumerate(prefix, start=1):

        delta = get_action_displacement(
            action=action,
            step_size=step_size,
            controller_aware=controller_aware,
            action_scale=action_scale
        )

        displacements[t] = (
            displacements[t - 1] + delta
        )

        opening = float(openings[t - 1, 0])

        # Gripper commands are independent of
        # Cartesian movement scaling.
        if action == "grasp":

            opening -= OPENING_STEP

        elif action == "release":

            opening += OPENING_STEP

        openings[t, 0] = np.clip(
            opening,
            0.0,
            1.0
        )

    endpoint = len(prefix)

    # Pad the remaining prediction horizon.
    displacements[endpoint + 1:] = (
        displacements[endpoint]
    )

    openings[endpoint + 1:] = (
        openings[endpoint]
    )

    # ========================================================
    # ROBOT POINT CLOUD TRAJECTORY
    # ========================================================

    robot_flows = (
        initial_points[None, :, :]
        + displacements[:, None, :]
    )

    opening_changed = not np.allclose(
        openings,
        initial_opening
    )

    if opening_changed:

        if len(initial_points) != 1024:

            raise ValueError(
                "Gripper manipulation requires "
                "1024 original robot points"
            )

        finger_axis = get_finger_axis(
            initial_points
        )

        for t in range(1, total_frames):

            opening_delta = (
                float(openings[t, 0])
                - initial_opening
            )

            width_delta = (
                opening_delta * MAX_GRIPPER_WIDTH
            )

            finger_translation = (
                0.5 * width_delta * finger_axis
            )

            robot_flows[
                t, FINGER_1_POINTS
            ] -= finger_translation

            robot_flows[
                t, FINGER_2_POINTS
            ] += finger_translation

    # ========================================================
    # NORMALS AND COLORS
    # ========================================================

    robot_normals = np.repeat(
        initial_normals[None, :, :],
        total_frames,
        axis=0
    )

    robot_colors = np.repeat(
        initial_colors[None, :, :],
        total_frames,
        axis=0
    )

    # ========================================================
    # GRIPPER POSE
    # ========================================================

    gripper_pose = np.repeat(
        initial_pose[None, :],
        total_frames,
        axis=0
    )

    gripper_pose[:, :3] += displacements

    # ========================================================
    # POINTWORLD INPUT CONTRACT
    # ========================================================

    trajectory = {
        "robot_flows": robot_flows,
        "robot_normals": robot_normals,
        "robot_colors": robot_colors,
        "right_gripper_pose": gripper_pose,
        "right_gripper_open": openings
    }

    return trajectory, endpoint