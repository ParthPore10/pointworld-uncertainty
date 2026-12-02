"""Geometry-aware object localization from RGB-D point clouds."""

import numpy as np

from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError


# ============================================================
# BOWL GEOMETRY PRIORS
# ============================================================

# Dimensions in meters.
# Same parameters used in offline evaluation.

BOTTOM_RADIUS = 0.032
TOP_RADIUS = 0.055

BOTTOM_HEIGHT = 0.008
TOP_HEIGHT = 0.053

VOXEL_SIZE = 0.002

MIN_POINTS = 30


# ============================================================
# 3D BOWL SURFACE FITTING
# ============================================================

def estimate_bowl_center_3d(points):
    """Estimate bowl base position and orientation."""

    points = np.asarray(
        points,
        dtype=np.float64
    ).reshape(-1, 3)

    points = points[
        np.isfinite(points).all(axis=1)
    ]

    if len(points) < MIN_POINTS:

        return None, {
            "method": "unavailable",
            "valid": False,
            "reason": "Insufficient observations"
        }

    raw_centroid = points.mean(axis=0)

    original_count = len(points)

    # Voxel downsampling reduces uneven sampling density.

    points = (
        np.unique(
            np.round(
                points / VOXEL_SIZE
            ).astype(np.int64),
            axis=0
        ) * VOXEL_SIZE
    )

    if len(points) < MIN_POINTS:

        return None, {
            "method": "unavailable",
            "valid": False,
            "reason": "Insufficient unique points"
        }

    origin = points.mean(axis=0)

    centered = points - origin

    def get_axis(parameters):

        axis = np.array([
            parameters[3],
            parameters[4],
            1.0
        ])

        return axis / np.linalg.norm(axis)

    def residuals(parameters):

        axis = get_axis(parameters)

        relative = (
            centered - parameters[:3]
        )

        # Height along the bowl's estimated axis.
        height = relative @ axis

        # Radial distance from the bowl axis.
        radial_vectors = (
            relative
            - height[:, None] * axis
        )

        radius = np.linalg.norm(
            radial_vectors,
            axis=1
        )

        # Approximate bowl surface of revolution.

        height_fraction = np.clip(
            (
                height - BOTTOM_HEIGHT
            ) / (
                TOP_HEIGHT - BOTTOM_HEIGHT
            ),
            0.0,
            1.0
        )

        expected_radius = (
            BOTTOM_RADIUS
            + (
                TOP_RADIUS - BOTTOM_RADIUS
            ) * height_fraction
        )

        radial_error = (
            radius - expected_radius
        )

        # Penalize points outside the expected
        # vertical extent of the bowl.

        bottom_error = 2.0 * np.minimum(
            height - BOTTOM_HEIGHT,
            0.0
        )

        top_error = 2.0 * np.maximum(
            height - TOP_HEIGHT,
            0.0
        )

        return np.concatenate([
            radial_error,
            bottom_error,
            top_error
        ])

    # Multiple initial orientations.

    orientations = [
        (0.0, 0.0),
        (0.6, 0.0),
        (-0.6, 0.0),
        (0.0, 0.6),
        (0.0, -0.6)
    ]

    best_result = None

    for a, b in orientations:

        axis = np.array([
            a,
            b,
            1.0
        ])

        axis /= np.linalg.norm(axis)

        initial = np.concatenate([
            -0.030 * axis,
            [a, b]
        ])

        try:

            result = least_squares(
                residuals,
                initial,
                loss="soft_l1",
                f_scale=0.003,
                max_nfev=80,
                bounds=(
                    [
                        -0.1,
                        -0.1,
                        -0.1,
                        -1.5,
                        -1.5
                    ],
                    [
                        0.1,
                        0.1,
                        0.1,
                        1.5,
                        1.5
                    ]
                )
            )

        except (
            ValueError,
            RuntimeError,
            np.linalg.LinAlgError
        ):

            continue

        if (
            best_result is None
            or result.cost < best_result.cost
        ):

            best_result = result

    if best_result is None:

        return None, {
            "method": "unavailable",
            "valid": False,
            "reason": "3D optimization failed"
        }

    # Estimated bowl base in world coordinates.

    center = (
        best_result.x[:3] + origin
    )

    axis = get_axis(
        best_result.x
    )

    tilt_deg = float(
        np.degrees(
            np.arccos(
                np.clip(
                    axis[2],
                    -1.0,
                    1.0
                )
            )
        )
    )

    fit_rmse = float(
        np.sqrt(
            np.mean(
                residuals(
                    best_result.x
                ) ** 2
            )
        )
    )

    # Derive rim center from estimated base and axis.

    rim_center = (
        center + TOP_HEIGHT * axis
    )

    bottom_center = (
        center + BOTTOM_HEIGHT * axis
    )

    center_shift = float(
        np.linalg.norm(
            center - raw_centroid
        )
    )

    diagnostics = {
        "method": "3d_bowl_surface_fit",

        "valid": bool(
            best_result.success
            and np.isfinite(center).all()
        ),

        "reference": "bowl_base",

        "estimated_axis":
            axis.tolist(),

        "estimated_tilt_deg":
            tilt_deg,

        "estimated_base_center":
            center.tolist(),

        "estimated_rim_center":
            rim_center.tolist(),

        "estimated_bottom_center":
            bottom_center.tolist(),

        "raw_centroid":
            raw_centroid.tolist(),

        "fit_rmse":
            fit_rmse,

        "optimization_cost":
            float(best_result.cost),

        "center_shift":
            center_shift,

        "num_points":
            int(original_count),

        "downsampled_points":
            int(len(points)),

        "bottom_radius":
            BOTTOM_RADIUS,

        "top_radius":
            TOP_RADIUS,

        "bottom_height":
            BOTTOM_HEIGHT,

        "top_height":
            TOP_HEIGHT
    }

    if not diagnostics["valid"]:

        diagnostics["reason"] = (
            "Unreliable 3D optimization"
        )

        return None, diagnostics

    return center, diagnostics


# ============================================================
# ROBUST 2D CIRCLE FITTING
# ============================================================

def fit_circle(points):
    """Fit a 2D circle using robust least squares."""

    points = np.asarray(
        points,
        dtype=np.float64
    )

    origin = points.mean(axis=0)

    centered = points - origin

    x = centered[:, 0]
    y = centered[:, 1]

    A = np.column_stack([
        2.0 * x,
        2.0 * y,
        np.ones(len(points))
    ])

    b = x**2 + y**2

    solution, _, rank, _ = np.linalg.lstsq(
        A,
        b,
        rcond=None
    )

    if rank < 3:

        raise ValueError(
            "Degenerate circle geometry"
        )

    cx, cy, c = solution

    radius_squared = c + cx**2 + cy**2

    if radius_squared <= 0:

        raise ValueError(
            "Invalid circle radius"
        )

    initial = np.array([
        cx,
        cy,
        np.sqrt(radius_squared)
    ])

    def residuals(parameters):

        center = parameters[:2]

        radius = parameters[2]

        distances = np.linalg.norm(
            centered - center,
            axis=1
        )

        return distances - radius

    result = least_squares(
        residuals,
        initial,
        loss="soft_l1",
        f_scale=0.003,
        bounds=(
            [-np.inf, -np.inf, 0.001],
            [np.inf, np.inf, np.inf]
        ),
        max_nfev=100
    )

    if not result.success:

        raise ValueError(
            "Circle optimization failed"
        )

    center = result.x[:2] + origin

    radius = float(result.x[2])

    errors = residuals(result.x)

    rmse = float(
        np.sqrt(
            np.mean(errors**2)
        )
    )

    return center, radius, rmse


# ============================================================
# ANGULAR COVERAGE
# ============================================================

def angular_coverage(points, center):
    """Measure how much circumference is observed."""

    vectors = points - center

    angles = np.sort(
        np.arctan2(
            vectors[:, 1],
            vectors[:, 0]
        )
    )

    wrapped = np.concatenate([
        angles,
        [angles[0] + 2.0 * np.pi]
    ])

    largest_gap = np.diff(
        wrapped
    ).max()

    coverage = (
        2.0 * np.pi - largest_gap
    )

    return float(
        np.degrees(coverage)
    )


# ============================================================
# 2D OBJECT LOCALIZATION
# ============================================================

def estimate_object_center_2d(
    points,
    object_type="plate"
):
    """Estimate horizontal center using robust circle fitting."""

    if object_type not in (
        "bowl",
        "plate"
    ):

        raise ValueError(
            f"Unsupported object type: {object_type}"
        )

    points = np.asarray(
        points,
        dtype=np.float64
    ).reshape(-1, 3)

    points = points[
        np.isfinite(points).all(axis=1)
    ]

    if len(points) == 0:

        return None, {
            "method": "unavailable",
            "valid": False
        }

    centroid = points.mean(axis=0)

    diagnostics = {
        "method": "visible_centroid",

        "valid": False,

        "num_points":
            int(len(points)),

        "raw_centroid":
            centroid.tolist()
    }

    if len(points) < MIN_POINTS:

        return centroid, diagnostics

    # Approximate the upper visible rim.

    z_threshold = np.percentile(
        points[:, 2],
        70
    )

    rim_points = points[
        points[:, 2] >= z_threshold
    ]

    xy = np.unique(
        rim_points[:, :2],
        axis=0
    )

    if len(xy) < 12:

        diagnostics["reason"] = (
            "Insufficient rim points"
        )

        return centroid, diagnostics

    try:

        hull = ConvexHull(xy)

        boundary = xy[hull.vertices]

        if len(boundary) < 8:

            raise ValueError(
                "Insufficient boundary points"
            )

        center_xy, radius, rmse = fit_circle(
            boundary
        )

        coverage = angular_coverage(
            boundary,
            center_xy
        )

        center_shift = float(
            np.linalg.norm(
                center_xy - centroid[:2]
            )
        )

        if object_type == "bowl":

            min_radius = 0.025
            max_radius = 0.090

        else:

            min_radius = 0.040
            max_radius = 0.150

        diagnostics.update({

            "radius":
                radius,

            "fit_rmse":
                rmse,

            "angular_coverage":
                coverage,

            "center_shift":
                center_shift,

            "boundary_points":
                int(len(boundary)),

            "candidate_center_xy":
                center_xy.tolist()
        })

        # Fit quality checks.

        if not min_radius <= radius <= max_radius:

            raise ValueError(
                "Estimated radius outside expected range"
            )

        if rmse > 0.008:

            raise ValueError(
                "Circle residual too large"
            )

        if coverage < 180.0:

            raise ValueError(
                "Insufficient angular coverage"
            )

        if center_shift > 0.100:

            raise ValueError(
                "Unreasonable center correction"
            )

        center = centroid.copy()

        center[:2] = center_xy

        diagnostics.update({

            "method":
                "circle_fit",

            "reference":
                "horizontal_center_visible_z",

            "valid":
                True
        })

        return center, diagnostics

    except (
        ValueError,
        RuntimeError,
        QhullError,
        np.linalg.LinAlgError
    ) as exc:

        diagnostics["reason"] = str(exc)

        return centroid, diagnostics


# ============================================================
# UNIFIED GEOMETRY INTERFACE
# ============================================================

def estimate_object_center(
    points,
    object_type="bowl"
):
    """Select the appropriate object localization method."""

    if object_type == "bowl":

        return estimate_bowl_center_3d(
            points
        )

    if object_type == "plate":

        return estimate_object_center_2d(
            points,
            object_type="plate"
        )

    raise ValueError(
        f"Unsupported object type: {object_type}"
    )