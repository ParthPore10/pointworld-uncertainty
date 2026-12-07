from scene import IsaacPointWorldScene

from pathlib import Path

from observation_adapter import (
    IsaacObservationAdapter
)


ROOT = Path(__file__).resolve().parents[1]


OUTPUT_PATH = (
    ROOT
    / "outputs"
    / "isaac"
    / "observation_0000.npz"
)


def main():

    scene = IsaacPointWorldScene()

    try:

        scene.setup()

        adapter = IsaacObservationAdapter(
            scene
        )

        adapter.setup()

        for _ in range(120):

            scene.step()

            observation = (
                scene.get_camera_observation()
            )

            if observation is not None:

                break

        else:

            raise RuntimeError(
                "No valid camera observation."
            )

        adapter.observe(OUTPUT_PATH)

        print("\nISAAC OBSERVATION CAPTURED")

        print("Output:", OUTPUT_PATH)

    finally:

        scene.close()


if __name__ == "__main__":
    main()