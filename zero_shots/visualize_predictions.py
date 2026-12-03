
from pathlib import Path

import numpy as np
import torch

import matplotlib
import argparse
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.animation import (
    FuncAnimation,
    PillowWriter
)

from matplotlib.colors import Normalize

from matplotlib.cm import ScalarMappable


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs/zero_shots"


SEED = 42

MAX_DISPLAY_POINTS = 6000

MOVEMENT_THRESHOLD = 0.005

FPS = 5


def load_data(prediction_path):

    data = torch.load(
        prediction_path,
        map_location="cpu",
        weights_only=False
    )

    gt = data["gt_scene_flows"][0].numpy()

    prediction = (
        data["predicted_scene_flows"][0].numpy()
    )


    robot = data["robot_flows"][0].numpy()

    colors = data["scene_colors"][0, 0].numpy()

    visibility = data["scene_visibility"][0].numpy()

    shift = data["shift_amount"].numpy().reshape(3)

    # Convert centered coordinates back to
    # original simulator world coordinates.
    gt = gt - shift

    prediction = prediction - shift

    robot = robot - shift

    colors = np.clip(colors, 0, 1)

    assert gt.shape == prediction.shape

    errors = np.linalg.norm(
        prediction - gt,
        axis=-1
    ) * 1000

    movement = np.linalg.norm(
        gt - gt[0:1],
        axis=-1
    ).max(axis=0)

    return {
        "gt": gt,
        "prediction": prediction,
        "robot": robot,
        "colors": colors,
        "visibility": visibility,
        "errors": errors,
        "movement": movement
    }


def select_points(data):

    rng = np.random.default_rng(SEED)

    movement = data["movement"]

    errors = data["errors"]

    # Retain all moving points.
    moving = np.flatnonzero(
        movement > MOVEMENT_THRESHOLD
    )

    # Retain high-error points for diagnosis.
    max_error = errors[1:].max(axis=0)

    threshold = np.percentile(max_error, 95)

    high_error = np.flatnonzero(
        max_error >= threshold
    )

    important = np.union1d(
        moving,
        high_error
    )

    remaining = np.setdiff1d(
        np.arange(len(movement)),
        important
    )

    budget = max(
        0,
        MAX_DISPLAY_POINTS - len(important)
    )

    sampled = rng.choice(
        remaining,
        size=min(budget, len(remaining)),
        replace=False
    )

    indices = np.sort(
        np.union1d(important, sampled)
    )

    print("Displayed points:", len(indices))

    print("Moving points:", len(moving))

    print("High-error points:", len(high_error))

    return indices


def configure_axis(ax, bounds):

    minimum, maximum = bounds

    ax.set_xlim(minimum[0], maximum[0])
    ax.set_ylim(minimum[1], maximum[1])
    ax.set_zlim(minimum[2], maximum[2])

    ax.set_box_aspect(
        maximum - minimum
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")

    ax.view_init(
        elev=25,
        azim=-60
    )

    ax.grid(False)

    ax.tick_params(labelsize=7)


def scatter_scene(ax, points, colors):

    return ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c=colors,
        s=2,
        alpha=0.85,
        depthshade=False
    )


def scatter_robot(ax, points):

    return ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c="#d946ef",
        s=7,
        alpha=1.0,
        depthshade=False,
        label="Gripper"
    )


def create_animation(data, indices,output_path):

    gt = data["gt"]

    prediction = data["prediction"]

    robot = data["robot"]

    errors = data["errors"]

    colors = data["colors"][indices]

    moving = (
        data["movement"][indices]
        > MOVEMENT_THRESHOLD
    )

    all_points = np.concatenate([
        gt.reshape(-1, 3),
        prediction.reshape(-1, 3),
        robot.reshape(-1, 3)
    ])

    minimum = all_points.min(axis=0) - 0.03

    maximum = all_points.max(axis=0) + 0.03

    bounds = (minimum, maximum)

    fig = plt.figure(
        figsize=(18, 7),
        facecolor="white"
    )

    axes = [
        fig.add_subplot(1, 3, i + 1, projection="3d")
        for i in range(3)
    ]

    cmap = plt.get_cmap("inferno")

    error_scale = max(
        float(np.percentile(errors[1:], 99)),
        1.0
    )

    norm = Normalize(
        vmin=0,
        vmax=error_scale,
        clip=True
    )

    scalar_map = ScalarMappable(
        norm=norm,
        cmap=cmap
    )

    scalar_map.set_array([])

    colorbar = fig.colorbar(
        scalar_map,
        ax=axes[2],
        shrink=0.55,
        pad=0.03
    )

    colorbar.set_label(
        "Prediction error (mm)"
    )

    heading = fig.suptitle(
        "",
        fontsize=17,
        fontweight="bold"
    )

    def update(t):

        for ax in axes:

            ax.clear()

            configure_axis(
                ax,
                bounds
            )

        # Panel 1: ground truth.
        scatter_scene(
            axes[0],
            gt[t, indices],
            colors
        )

        scatter_robot(
            axes[0],
            robot[t]
        )

        axes[0].set_title(
            "Simulator Ground Truth",
            fontsize=13
        )

        # Panel 2: model predictions.
        scatter_scene(
            axes[1],
            prediction[t, indices],
            colors
        )

        scatter_robot(
            axes[1],
            robot[t]
        )

        axes[1].set_title(
            "PointWorld Zero-Shot Prediction",
            fontsize=13
        )

        # Panel 3: prediction error.
        error_colors = cmap(
            norm(errors[t, indices])
        )

        scatter_scene(
            axes[2],
            gt[t, indices],
            error_colors
        )

        scatter_robot(
            axes[2],
            robot[t]
        )

        axes[2].set_title(
            f"Spatial Error | "
            f"Mean: {errors[t].mean():.2f} mm",
            fontsize=13
        )

        # Highlight points that actually move.
        for ax, flows in [
            (axes[0], gt),
            (axes[1], prediction)
        ]:

            points = flows[t, indices][moving]

            ax.scatter(
                points[:, 0],
                points[:, 1],
                points[:, 2],
                s=10,
                facecolors="none",
                edgecolors="#00bcd4",
                linewidths=0.7,
                depthshade=False
            )

        heading.set_text(
            f"PointWorld on LIBERO | "
            f"Step {t}/10 | "
            f"Time: {t * 0.1:.1f}s"
        )

        print(f"Rendering frame {t + 1}/{len(gt)}")

    fig.text(
        0.5,
        0.06,
        "Magenta: recorded gripper trajectory | "
        "Cyan outlines: ground-truth moving points",
        ha="center",
        fontsize=10
    )

    animation = FuncAnimation(
        fig,
        update,
        frames=len(gt),
        interval=1000 / FPS,
        repeat=True
    )

    animation.save(
        output_path,
        writer=PillowWriter(fps=FPS),
        dpi=110
    )

    plt.close(fig)

    print("\nSaved animation:", output_path)


def main():

    parser = argparse.ArgumentParser(
        description="Visualize PointWorld predictions"
    )

    parser.add_argument(
        "--start-frame",
        type=int,
        default=30
    )

    cli_args = parser.parse_args()

    start_frame = cli_args.start_frame

    if start_frame < 0:
        parser.error("--start-frame must be non-negative")

    prediction_path = (
        OUTPUT_DIR
        / f"predictions_{start_frame:04d}_workspace.pt"
    )

    output_path = (
        OUTPUT_DIR
        / f"prediction_comparison_{start_frame:04d}_workspace.gif"
    )

    if not prediction_path.is_file():
        raise FileNotFoundError(
            f"Predictions not found: {prediction_path}"
        )

    print("Start frame:", start_frame)
    print("Prediction path:", prediction_path)

    data = load_data(prediction_path)

    indices = select_points(data)

    create_animation(
        data,
        indices,
        output_path
    )

    print("\nVISUALIZATION COMPLETED")


if __name__ == "__main__":
    main()
