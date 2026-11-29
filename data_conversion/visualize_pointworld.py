import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from pathlib import Path


def main():

    root = Path(__file__).resolve().parent.parent

    with np.load(
        root / "outputs/correspondence/demo_0_trajectories.npz"
    ) as data:

        trajectories = data["trajectories"]
        colors = data["colors"] / 255.0

    visibility = np.load(
        root / "outputs/visibility/demo_0_visibility.npy"
    )

    displacement = np.linalg.norm(
        trajectories - trajectories[0],
        axis=-1
    )

    moving = displacement.max(axis=0) > 0.01

    # Keep moving points and nearby environment.
    initial = trajectories[0]

    roi = (
        (initial[:, 0] > -0.8)
        & (initial[:, 0] < 0.5)
        & (np.abs(initial[:, 1]) < 0.65)
        & (initial[:, 2] > 0.65)
    )

    selected = roi | moving

    trajectories = trajectories[:, selected]
    colors = colors[selected]
    moving = moving[selected]
    visibility = visibility[:, selected]

    num_frames = len(trajectories)

    fig = plt.figure(figsize=(14, 7))

    fig.patch.set_facecolor("#101010")

    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")

    def configure_axis(ax, title):

        ax.set_facecolor("#101010")
        ax.set_title(title, color="white", fontsize=13)

        ax.set_xlim(-0.8, 0.5)
        ax.set_ylim(-0.65, 0.65)
        ax.set_zlim(0.65, 1.55)

        ax.set_box_aspect((1.3, 1.3, 0.9))

        ax.view_init(elev=25, azim=-120)
        ax.set_axis_off()

    def update(t):

        ax1.clear()
        ax2.clear()

        configure_axis(
            ax1, "3D World Representation"
        )

        configure_axis(
            ax2, "Motion and Visibility"
        )

        points = trajectories[t]

        # Left: original RGB-colored point cloud.
        ax1.scatter(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            c=colors,
            s=2,
            depthshade=False
        )

        # Right: motion and observability.
        motion_colors = np.full(
            (len(points), 3), 0.35
        )

        # Moving visible points: cyan.
        motion_colors[moving & visibility[t]] = [
            0.0, 0.9, 1.0
        ]

        # Moving hidden points: orange.
        motion_colors[moving & ~visibility[t]] = [
            1.0, 0.45, 0.0
        ]

        ax2.scatter(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            c=motion_colors,
            s=3,
            depthshade=False
        )

        fig.suptitle(
            f"PointWorld Representation | Frame {t:03d}",
            color="white",
            fontsize=18
        )

        if t % 10 == 0:
            print(f"Rendering frame {t}/{num_frames - 1}")

    animation = FuncAnimation(
        fig,
        update,
        frames=num_frames,
        interval=100
    )

    output_dir = root / "outputs/videos"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "pointworld_demo.gif"

    animation.save(
        str(output_path),
        writer=PillowWriter(fps=10),
        dpi=100
    )

    plt.close(fig)

    print("Saved:", output_path)


if __name__ == "__main__":
    main()