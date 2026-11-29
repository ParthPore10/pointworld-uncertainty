import numpy as np
import imageio.v2 as imageio

from pathlib import Path

from replay import (
    load_task,
    load_demo,
    create_env,
    restore_frame
)


def main():

    root = Path(__file__).resolve().parent.parent

    task, dataset_path, bddl_path = load_task()
    demo = load_demo(dataset_path)

    # Higher resolution for visualization.
    env = create_env(bddl_path, resolution=512)

    output_dir = root / "outputs" / "videos"
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    num_frames = len(demo["states"]) - 1

    try:

        for t in range(num_frames):

            obs = restore_frame(env, demo, t)

            # External camera.
            external = np.flipud(
                obs["agentview_image"]
            ).copy()

            # Robot wrist camera.
            wrist = np.flipud(
                obs["robot0_eye_in_hand_image"]
            ).copy()

            # Combine both perspectives side by side.
            combined = np.concatenate(
                [external, wrist],
                axis=1
            )

            frames.append(combined)

            if t % 10 == 0:
                print(f"Rendered frame {t}/{num_frames - 1}")

        output_path = output_dir / "demo_0_simulation.gif"

        imageio.mimsave(
            str(output_path),
            frames,
            format="GIF",
            duration=100,
            loop=0
        )

        print("\nSimulation saved:", output_path)

    finally:
        env.close()


if __name__ == "__main__":
    main()