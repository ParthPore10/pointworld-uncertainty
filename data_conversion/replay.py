import os
import h5py
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.binding_utils import MjRenderContextOffscreen

def load_task(task_id=0):
    """Load a LIBERO-Spatial task and its dataset path."""

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(task_id)

    dataset_path = os.path.join(
        get_libero_path("datasets"),
        "libero_spatial",
        task.bddl_file.replace(".bddl", "_demo.hdf5")
    )

    bddl_path = os.path.join(
        get_libero_path("bddl_files"),
        task.problem_folder,
        task.bddl_file
    )

    return task, dataset_path, bddl_path


def load_demo(dataset_path, demo_id=0):
    """Load recorded demonstration data."""

    with h5py.File(dataset_path, "r") as f:
        demo = f[f"data/demo_{demo_id}"]

        return {
            "states": demo["states"][:],
            "actions": demo["actions"][:],
            "joints": demo["obs/joint_states"][:],
            "eef": demo["obs/ee_pos"][:],
            "rgb": demo["obs/agentview_rgb"][:]
        }


def create_env(bddl_path, resolution=128,camera_height=None, camera_width=None):
    """Initialize LIBERO with multisampling disabled."""

    original_init = MjRenderContextOffscreen.__init__

    def patched_init(self, sim, *args, **kwargs):

        sim.model.vis.quality.offsamples = 0

        original_init(self, sim, *args, **kwargs)

    MjRenderContextOffscreen.__init__ = patched_init

    try:

        env = OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            camera_heights= resolution if camera_height is None else camera_height,
            camera_widths= resolution if camera_width is None else camera_width,
            camera_depths=True
        )

        env.seed(42)
        env.reset()

        return env

    finally:

        MjRenderContextOffscreen.__init__ = original_init


def restore_frame(env, demo, timestep):
    """Restore a simulator state aligned with its observation."""

    # One-step offset validated for demo_0.
    state_index = timestep + 1

    if timestep < 0 or state_index >= len(demo["states"]):
        raise IndexError("No corresponding simulator state")

    return env.set_init_state(
        demo["states"][state_index]
    )


def validate_frame(env, demo, timestep):
    """Compare reconstructed and recorded observations."""

    obs = restore_frame(env, demo, timestep)

    joint_error = np.linalg.norm(
        obs["robot0_joint_pos"] - demo["joints"][timestep]
    )

    eef_error = np.linalg.norm(
        obs["robot0_eef_pos"] - demo["eef"][timestep]
    )

    rgb_error = np.abs(
        obs["agentview_image"].astype(np.float32)
        - demo["rgb"][timestep].astype(np.float32)
    ).mean()

    return {
        "joint_error": joint_error,
        "eef_error": eef_error,
        "rgb_error": rgb_error
    }


def main():

    task, dataset_path, bddl_path = load_task()

    print("Task:", task.language)

    demo = load_demo(dataset_path)
    env = create_env(bddl_path)

    try:
        print("Recorded states:", demo["states"].shape)
        print("Recorded actions:", demo["actions"].shape)

        errors = []

        for t in range(len(demo["states"]) - 1):
            result = validate_frame(env, demo, t)
            errors.append(result)

        print("\nValidation results")

        for key in errors[0]:
            values = np.array([e[key] for e in errors])

            print(f"\n{key}")
            print("Mean:", values.mean())
            print("Max:", values.max())

        print("\nSTATE VALIDATION COMPLETED")

    finally:
        env.close()


if __name__ == "__main__":
    main()