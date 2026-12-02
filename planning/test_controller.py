"""Independent Cartesian controller test."""

import os
import sys
import numpy as np

from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "data_conversion")
)

from replay import (
    load_task,
    load_demo,
    create_env,
    restore_frame
)

from robot_trajectory import extract_gripper_state


DIRECTIONS = {
    "forward":  [1, 0, 0],
    "backward": [-1, 0, 0],
    "left":     [0, 1, 0],
    "right":    [0, -1, 0],
    "up":       [0, 0, 1],
    "down":     [0, 0, -1],
    "hold":     [0, 0, 0]
}


def test_action(env, demo, action, start_frame=50):

    obs = restore_frame(
        env,
        demo,
        start_frame
    )

    env.env.sim.forward()

    controller = env.env.robots[0].controller

    controller.update(force=True)
    controller.reset_goal()

    before, opening, _ = extract_gripper_state(
        env, obs
    )

    direction = np.asarray(
        DIRECTIONS[action],
        dtype=np.float64
    )

    command = np.zeros(7, dtype=np.float32)

    # Use normalized controller commands.
    command[:3] = direction * 0.5

    command[6] = (
        -1.0 if opening > 0.5 else 1.0
    )

    print(f"\nACTION: {action.upper()}")
    print("-" * 50)

    print("Initial position:", before[:3])
    print("Command:", command)

    for step in range(10):

        obs, reward, done, info = env.step(
            command
        )

        after, _, _ = extract_gripper_state(
            env, obs
        )

        displacement = (
            after[:3] - before[:3]
        ) * 1000

        print(
            f"Step {step + 1:02d}: "
            f"X={displacement[0]:8.3f} mm | "
            f"Y={displacement[1]:8.3f} mm | "
            f"Z={displacement[2]:8.3f} mm"
        )

        if done:
            break


def main():

    task, dataset_path, bddl_path = load_task(5)

    demo = load_demo(
        dataset_path,
        demo_id=20
    )

    print("Task:", task.language)

    env = create_env(bddl_path)

    try:

        controller = env.env.robots[0].controller

        print("\nCONTROLLER CONFIGURATION")
        print("=" * 50)

        print("Controller:", type(controller).__name__)
        print("Input max:", controller.input_max)
        print("Input min:", controller.input_min)
        print("Output max:", controller.output_max)
        print("Output min:", controller.output_min)

        for action in DIRECTIONS:

            test_action(
                env,
                demo,
                action,
                start_frame=50
            )

        print("\nCONTROLLER TEST COMPLETED")

    finally:

        env.close()


if __name__ == "__main__":
    main()