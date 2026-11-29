import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation

from replay import (
    load_task,
    load_demo,
    create_env,
    restore_frame
)

from pointcloud import save_ply


GRIPPER_GEOMETRIES = [
    "gripper0_hand_visual",
    "gripper0_finger1_visual",
    "gripper0_finger2_visual"
]


def get_mesh_triangles(sim, geom_id):
    """Extract compiled MuJoCo mesh triangles."""

    model = sim.model

    mesh_id = int(model.geom_dataid[geom_id])

    vertex_start = int(model.mesh_vertadr[mesh_id])
    vertex_count = int(model.mesh_vertnum[mesh_id])

    face_start = int(model.mesh_faceadr[mesh_id])
    face_count = int(model.mesh_facenum[mesh_id])

    vertices = np.asarray(
        model.mesh_vert[
            vertex_start:vertex_start + vertex_count
        ]
    )

    faces = np.asarray(
        model.mesh_face[
            face_start:face_start + face_count
        ]
    ).reshape(-1, 3)

    assert faces.min() >= 0
    assert faces.max() < len(vertices)

    return vertices[faces]


def sample_mesh(triangles, count, rng):
    """Sample surface points proportional to triangle area."""

    edge1 = triangles[:, 1] - triangles[:, 0]
    edge2 = triangles[:, 2] - triangles[:, 0]

    cross = np.cross(edge1, edge2)

    lengths = np.linalg.norm(cross, axis=1)

    valid = lengths > 1e-10

    triangles = triangles[valid]
    cross = cross[valid]
    lengths = lengths[valid]

    areas = lengths / 2.0

    probabilities = areas / areas.sum()

    indices = rng.choice(
        len(triangles),
        size=count,
        p=probabilities
    )

    selected = triangles[indices]

    uv = rng.random((count, 2))

    mask = uv.sum(axis=1) > 1.0
    uv[mask] = 1.0 - uv[mask]

    u = uv[:, 0:1]
    v = uv[:, 1:2]
    w = 1.0 - u - v

    points = (
        w * selected[:, 0]
        + u * selected[:, 1]
        + v * selected[:, 2]
    )

    normals = (
        cross[indices]
        / lengths[indices, None]
    )

    return (
        points.astype(np.float32),
        normals.astype(np.float32)
    )


def initialize_robot_points(env, seed=42):
    """Sample persistent geometry-local gripper points."""

    sim = env.env.sim
    rng = np.random.default_rng(seed)

    points = []
    normals = []
    colors = []
    geom_ids = []

    # Explicit preliminary sampling budget.
    counts = [512, 256, 256]

    for name, count in zip(
        GRIPPER_GEOMETRIES, counts
    ):

        geom_id = sim.model.geom_name2id(name)

        triangles = get_mesh_triangles(
            sim, geom_id
        )

        p, n = sample_mesh(
            triangles, count, rng
        )

        rgb = np.asarray(
            sim.model.geom_rgba[geom_id, :3]
        )

        points.append(p)
        normals.append(n)

        colors.append(
            np.tile(rgb, (count, 1))
        )

        geom_ids.append(
            np.full(count, geom_id, dtype=np.int32)
        )

        print(name, "Sampled points:", count)

    return {
        "local_points": np.concatenate(points),
        "local_normals": np.concatenate(normals),
        "colors": np.concatenate(colors),
        "geom_ids": np.concatenate(geom_ids)
    }


def transform_robot_points(env, robot):
    """Transform sampled geometry into world coordinates."""

    sim = env.env.sim

    ids = robot["geom_ids"]

    positions = np.asarray(
        sim.data.geom_xpos
    )[ids]

    rotations = np.asarray(
        sim.data.geom_xmat
    ).reshape(-1, 3, 3)[ids]

    points = np.einsum(
        "nij,nj->ni",
        rotations,
        robot["local_points"]
    ) + positions

    normals = np.einsum(
        "nij,nj->ni",
        rotations,
        robot["local_normals"]
    )

    return points, normals


def extract_gripper_state(env, obs):
    """Extract physical gripper pose and opening."""

    sim = env.env.sim

    site_id = sim.model.site_name2id(
        "gripper0_grip_site"
    )

    position = np.asarray(
        sim.data.site_xpos[site_id]
    ).copy()

    rotation = np.asarray(
        sim.data.site_xmat[site_id]
    ).reshape(3, 3)

    # Quaternion convention: qx, qy, qz, qw.
    quaternion = Rotation.from_matrix(
        rotation
    ).as_quat()

    pose = np.concatenate([
        position, quaternion
    ])

    fingers = np.asarray(
        obs["robot0_gripper_qpos"]
    )

    width = fingers[0] - fingers[1]

    opening = np.clip(
        width / 0.08, 0.0, 1.0
    )

    return pose, opening, fingers


def main():

    root = Path(__file__).resolve().parent.parent

    _, dataset_path, bddl_path = load_task()

    demo = load_demo(dataset_path)
    env = create_env(bddl_path)

    try:

        restore_frame(env, demo, 0)

        robot = initialize_robot_points(env)

        flows = []
        normals = []
        poses = []
        openings = []
        joint_positions = []
        finger_positions = []

        num_frames = len(demo["states"]) - 1

        for t in range(num_frames):

            obs = restore_frame(env, demo, t)

            points, point_normals = (
                transform_robot_points(env, robot)
            )

            pose, opening, fingers = (
                extract_gripper_state(env, obs)
            )

            flows.append(points)
            normals.append(point_normals)
            poses.append(pose)
            openings.append(opening)

            joint_positions.append(
                obs["robot0_joint_pos"].copy()
            )

            finger_positions.append(
                fingers.copy()
            )

            if t % 10 == 0:
                print(
                    f"Frame {t:03d} | "
                    f"Opening: {opening:.3f}"
                )

        flows = np.asarray(flows, dtype=np.float32)
        normals = np.asarray(normals, dtype=np.float32)

        poses = np.asarray(poses, dtype=np.float32)

        # Keep quaternion signs temporally consistent.
        for t in range(1, len(poses)):
            if np.dot(
                poses[t, 3:], poses[t - 1, 3:]
            ) < 0:
                poses[t, 3:] *= -1

        openings = np.asarray(
            openings, dtype=np.float32
        ).reshape(-1, 1)

        colors = np.broadcast_to(
            robot["colors"][None, :, :],
            flows.shape
        ).astype(np.float32).copy()

        joint_positions = np.asarray(
            joint_positions, dtype=np.float32
        )

        finger_positions = np.asarray(
            finger_positions, dtype=np.float32
        )

        assert np.isfinite(flows).all()
        assert np.isfinite(normals).all()

        assert np.allclose(
            np.linalg.norm(normals, axis=-1),
            1.0,
            atol=1e-5
        )

        assert np.allclose(
            np.linalg.norm(poses[:, 3:], axis=-1),
            1.0,
            atol=1e-5
        )

        print("\nROBOT TRAJECTORY VALIDATION")

        print("Robot flows:", flows.shape)
        print("Robot normals:", normals.shape)
        print("Robot colors:", colors.shape)
        print("Gripper poses:", poses.shape)
        print("Gripper opening:", openings.shape)
        print("Joint positions:", joint_positions.shape)
        print("Finger positions:", finger_positions.shape)

        print("Minimum opening:", openings.min())
        print("Maximum opening:", openings.max())

        displacement = np.linalg.norm(
            flows - flows[0], axis=-1
        )

        print(
            "Maximum robot displacement:",
            displacement.max()
        )

        output_dir = root / "outputs/robot"

        output_dir.mkdir(
            parents=True, exist_ok=True
        )

        np.savez_compressed(
            output_dir / "demo_0_robot.npz",
            robot_flows=flows,
            robot_normals=normals,
            robot_colors=colors,
            right_gripper_pose=poses,
            right_gripper_open=openings,
            joint_positions=joint_positions,
            finger_positions=finger_positions,
            geom_ids=robot["geom_ids"]
        )

        for t in [0, 25, 50, 75, 96]:

            save_ply(
                output_dir / f"robot_{t:04d}.ply",
                flows[t],
                np.clip(
                    colors[t] * 255, 0, 255
                ).astype(np.uint8)
            )

        print("\nROBOT TRAJECTORY COMPLETED")

    finally:
        env.close()


if __name__ == "__main__":
    main()
