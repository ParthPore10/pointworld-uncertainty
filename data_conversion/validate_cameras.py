from replay import (
    load_task,
    load_demo,
    create_env,
    restore_frame
)

from camera import extract_camera


def main():

    _, dataset_path, bddl_path = load_task()

    demo = load_demo(dataset_path)

    env = create_env(
        bddl_path,
        camera_height=180,
        camera_width=320
    )

    try:

        obs = restore_frame(env, demo, 30)

        cameras = [
            "agentview",
            "robot0_eye_in_hand"
        ]

        for name in cameras:

            camera = extract_camera(
                env, obs, camera_name=name
            )

            print("\nCamera:", name)
            print("RGB:", camera["rgb"].shape)
            print("Depth:", camera["depth"].shape)
            print("Geometry:", camera["geom_ids"].shape)

            print("Intrinsics:")
            print(camera["intrinsics"])

            print("Camera-to-world:")
            print(camera["camera_to_world"])

            assert camera["rgb"].shape == (180, 320, 3)
            assert camera["depth"].shape == (180, 320)
            assert camera["geom_ids"].shape == (180, 320)

        print("\nPOINTWORLD CAMERA CONTRACT PASSED")

    finally:
        env.close()


if __name__ == "__main__":
    main()