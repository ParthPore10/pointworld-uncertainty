import numpy as np

from pathlib import Path

from replay import (
    load_task,
    load_demo,
    create_env,
    restore_frame
)

from camera import extract_camera
from pointcloud import generate_pointcloud
from normals import estimate_normals

from correspondence import (
    get_body_transforms,
    world_to_local,
    local_to_world
)


CAMERAS = [
    "agentview",
    "robot0_eye_in_hand"
]

START_FRAME = 30
HORIZON = 10
STRIDE = 2

HEIGHT = 180
WIDTH = 320


def get_robot_body_mask(sim):
    """Identify robot bodies to exclude from scene points."""

    mask = np.zeros(
        sim.model.nbody,
        dtype=bool
    )

    for body_id in range(sim.model.nbody):

        name = sim.model.body_id2name(body_id)

        direct_match = bool(
            name and name.startswith(
                ("robot0", "gripper0")
            )
        )

        parent = int(
            sim.model.body_parentid[body_id]
        )

        inherited = (
            mask[parent] if body_id > 0 else False
        )

        mask[body_id] = direct_match or inherited

    return mask


def initialize_scene(env, camera):

    sim = env.env.sim

    cloud = generate_pointcloud(camera)

    points = cloud["points"]
    colors = cloud["colors"]

    geom_ids = camera["geom_ids"]

    normals, normal_valid = estimate_normals(
        points,
        geom_ids,
        camera["camera_to_world"][:3, 3]
    )

    points = points.reshape(-1, 3)
    colors = colors.reshape(-1, 3)

    normals = normals.reshape(-1, 3)
    normal_valid = normal_valid.reshape(-1)

    geom_ids = geom_ids.reshape(-1)

    depth = camera["depth"].reshape(-1)

    valid = (
        (geom_ids >= 0)
        & (geom_ids < sim.model.ngeom)
        & np.isfinite(points).all(axis=1)
        & np.isfinite(depth)
        & (depth > 0)
        & normal_valid
    )

    points = points[valid]
    colors = colors[valid]
    normals = normals[valid]
    geom_ids = geom_ids[valid]

    body_ids = np.asarray(
        sim.model.geom_bodyid
    )[geom_ids]

    # Remove robot points from the scene.
    robot_bodies = get_robot_body_mask(sim)

    keep = ~robot_bodies[body_ids]

    points = points[keep]
    colors = colors[keep]
    normals = normals[keep]
    geom_ids = geom_ids[keep]
    body_ids = body_ids[keep]

    positions, rotations = get_body_transforms(env)

    local_points = world_to_local(
        points,
        body_ids,
        positions,
        rotations
    )

    local_normals = np.einsum(
        "nji,nj->ni",
        rotations[body_ids],
        normals
    )

    return {
        "local_points": local_points,
        "local_normals": local_normals,
        "colors": colors,
        "geom_ids": geom_ids,
        "body_ids": body_ids
    }


def transform_scene(env, scene):

    positions, rotations = get_body_transforms(env)

    body_ids = scene["body_ids"]

    points = local_to_world(
        scene["local_points"],
        body_ids,
        positions,
        rotations
    )

    normals = np.einsum(
        "nij,nj->ni",
        rotations[body_ids],
        scene["local_normals"]
    )

    return (
        points.astype(np.float32),
        normals.astype(np.float32)
    )


def compute_visibility(
    points,
    geom_ids,
    camera,
    tolerance=0.015
):
    """Check projection, geometry identity and depth."""

    transform = camera["camera_to_world"]

    rotation = transform[:3, :3]
    translation = transform[:3, 3]

    camera_points = (
        points - translation
    ) @ rotation

    x, y, z = camera_points.T

    K = camera["intrinsics"]

    height, width = camera["depth"].shape

    valid = (
        np.isfinite(camera_points).all(axis=1)
        & (z > 1e-6)
    )

    safe_z = np.where(valid, z, 1.0)

    u = K[0, 0] * x / safe_z + K[0, 2]
    v = K[1, 1] * y / safe_z + K[1, 2]

    valid &= (
        (u >= -0.5)
        & (u < width - 0.5)
        & (v >= -0.5)
        & (v < height - 0.5)
    )

    indices = np.flatnonzero(valid)

    ui = np.floor(
        u[indices] + 0.5
    ).astype(np.int32)

    vi = np.floor(
        v[indices] + 0.5
    ).astype(np.int32)

    observed_depth = camera["depth"][vi, ui]

    observed_geom = camera["geom_ids"][vi, ui]

    depth_valid = (
        np.isfinite(observed_depth)
        & (observed_depth > 0)
    )

    visible = np.zeros(
        len(points), dtype=bool
    )

    visible[indices] = (
        depth_valid
        & (observed_geom == geom_ids[indices])
        & (
            np.abs(
                z[indices] - observed_depth
            ) <= tolerance
        )
    )

    return visible


def build_camera_sample(
    env,
    demo,
    camera_name,
    frame_indices
):

    obs = restore_frame(
        env, demo, int(frame_indices[0])
    )

    initial_camera = extract_camera(
        env, obs, camera_name=camera_name
    )

    scene = initialize_scene(
        env, initial_camera
    )

    flows = []
    normals = []
    visibility = []

    for frame in frame_indices:

        obs = restore_frame(
            env, demo, int(frame)
        )

        points, point_normals = transform_scene(
            env, scene
        )

        camera = extract_camera(
            env, obs, camera_name=camera_name
        )

        visible = compute_visibility(
            points,
            scene["geom_ids"],
            camera
        )

        flows.append(points)
        normals.append(point_normals)
        visibility.append(visible)

    flows = np.asarray(
        flows, dtype=np.float32
    )

    normals = np.asarray(
        normals, dtype=np.float32
    )

    visibility = np.asarray(
        visibility, dtype=bool
    )

    colors = np.broadcast_to(
        scene["colors"][None, :, :],
        flows.shape
    ).astype(np.uint8).copy()

    # Rigid-body simulator trajectories remain
    # defined even when a point is occluded.
    depth_valid = np.isfinite(flows).all(axis=-1)

    print("\nCamera:", camera_name)

    print("Scene flows:", flows.shape)
    print("Scene normals:", normals.shape)
    print("Scene colors:", colors.shape)

    print(
        "Initial visibility:",
        visibility[0].mean()
    )

    print(
        "Mean visibility:",
        visibility.mean()
    )

    print(
        "Maximum displacement:",
        np.linalg.norm(
            flows - flows[0],
            axis=-1
        ).max()
    )

    assert flows.shape[0] == HORIZON + 1
    assert flows.shape[1] > 0

    assert np.isfinite(flows).all()
    assert np.isfinite(normals).all()

    assert np.allclose(
        np.linalg.norm(normals, axis=-1),
        1.0,
        atol=1e-4
    )

    assert visibility[0].mean() > 0.99

    return {
        "scene_flows": flows,
        "scene_colors": colors,
        "scene_normals": normals,
        "scene_visibility": visibility,
        "scene_depth_valid_mask": depth_valid,

        "initial_rgb": initial_camera[
            "rgb"
        ].astype(np.uint8),

        "initial_depth": initial_camera[
            "depth"
        ].astype(np.float32),

        "intrinsic": initial_camera[
            "intrinsics"
        ].astype(np.float32),

        # PointWorld expects world-to-camera.
        "extrinsic": np.linalg.inv(
            initial_camera["camera_to_world"]
        ).astype(np.float32)
    }


def main():

    root = Path(__file__).resolve().parent.parent

    _, dataset_path, bddl_path = load_task()

    demo = load_demo(dataset_path)

    frame_indices = np.arange(
        START_FRAME,
        START_FRAME + (HORIZON + 1) * STRIDE,
        STRIDE
    )

    assert frame_indices[-1] < len(demo["states"]) - 1

    print("Frame indices:", frame_indices)

    robot_path = (
        root / "outputs/robot/demo_0_robot.npz"
    )

    sample = {}

    with np.load(robot_path) as robot:

        for key in [
            "robot_flows",
            "robot_normals",
            "right_gripper_pose",
            "right_gripper_open",
            "joint_positions"
        ]:

            sample[key] = robot[key][
                frame_indices
            ].copy()

        sample["robot_colors"] = np.clip(
            robot["robot_colors"][
                frame_indices
            ] * 255,
            0,
            255
        ).astype(np.uint8)

        # Store physical finger positions without
        # assuming DROID's gripper joint convention.
        sample["finger_positions"] = robot[
            "finger_positions"
        ][frame_indices].copy()

    env = create_env(
        bddl_path,
        camera_height=HEIGHT,
        camera_width=WIDTH
    )

    try:

        for index, name in enumerate(CAMERAS):

            camera_sample = build_camera_sample(
                env,
                demo,
                name,
                frame_indices
            )

            prefix = f"camera_{index}"

            for key, value in camera_sample.items():

                sample[
                    f"{prefix}_{key}"
                ] = value

        sample["__key__"] = np.asarray(
            f"libero_task0_demo0_{START_FRAME}"
        )

        sample["__domain__"] = np.asarray(
            "libero"
        )

        sample["frame_indices"] = frame_indices

        output_dir = (
            root / "outputs/pointworld_samples"
        )

        output_dir.mkdir(
            parents=True, exist_ok=True
        )

        output_path = (
            output_dir
            / f"sample_{START_FRAME:04d}.npz"
        )

        np.savez_compressed(
            output_path, **sample
        )

        print("\nFINAL SAMPLE VALIDATION")

        for key, value in sample.items():

            print(
                f"{key:40s}",
                value.shape,
                value.dtype
            )

        print("\nSaved:", output_path)
        print("LIBERO SAMPLE COMPLETED")

    finally:
        env.close()


if __name__ == "__main__":
    main()