import numpy as np

from replay import (
    load_task,
    load_demo,
    create_env,
    restore_frame
)

from camera import extract_camera
from pointcloud import generate_pointcloud
from validate_alignment import evaluate_alignment
from validate_render import extract_synchronized_render

from robosuite.utils.binding_utils import (
    MjRenderContextOffscreen
)


def disable_msaa():
    """Disable MSAA before rendering context creation."""

    original_init = MjRenderContextOffscreen.__init__

    def patched_init(self, sim, *args, **kwargs):

        sim.model.vis.quality.offsamples = 0

        original_init(self, sim, *args, **kwargs)

    MjRenderContextOffscreen.__init__ = patched_init

    return original_init


def main():

    original_init = disable_msaa()

    env = None

    try:

        task, dataset_path, bddl_path = load_task()

        demo = load_demo(dataset_path)
        env = create_env(bddl_path)

        sim = env.env.sim

        print(
            "Configured offscreen samples:",
            sim.model.vis.quality.offsamples
        )

        print(
            "Actual offscreen samples:",
            sim._render_context_offscreen.con.offSamples
        )

        for t in [0, 25, 50, 75, 96]:

            obs = restore_frame(env, demo, t)

            camera = extract_camera(env, obs)

            depth, geom_ids = (
                extract_synchronized_render(env)
            )

            camera["depth"] = depth

            cloud = generate_pointcloud(camera)

            results = evaluate_alignment(
                env,
                cloud["points"],
                geom_ids
            )

            print(f"\n{'=' * 50}")
            print(f"FRAME {t} — MSAA DISABLED")
            print("=" * 50)

            for key, value in results.items():

                print(f"{key}: {value:.6f}")

        print("\nMSAA VALIDATION COMPLETED")

    finally:

        MjRenderContextOffscreen.__init__ = original_init

        if env is not None:
            env.close()


if __name__ == "__main__":
    main()