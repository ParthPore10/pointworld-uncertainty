"""Inference bridge for PointWorld and a corresponding-point goal heuristic."""

import math
import torch

from .search import Evaluation


class PointWorldEvaluator:
    """Evaluate action prefixes using the existing model.forward interface.

    build_batch(prefix) returns (data_dict, endpoint_index). It must construct a
    NEW model-ready batch from the SAME observation each time, including robot
    coordinates, features, masks and domain. Pad the proposed trajectory to the
    model's trained horizon using valid hold controls. endpoint_index identifies
    the last proposed control before padding; frame zero is the current scene.

    score(prefix, output, batch, endpoint_index) returns an Evaluation and must
    check constraints across every executed-prefix frame. No simulated RGB-D
    observations or robot kinematics are invented here. Use one scene per call.
    """

    def __init__(self, model, build_batch, score):
        self.model = model
        self.build_batch = build_batch
        self.score = score

    def __call__(self, prefix):
        if self.model.training:
            raise ValueError("Call model.eval() before planning")
        batch, endpoint = self.build_batch(prefix)
        trajectory = batch["robot_flows"]
        if trajectory.ndim != 4 or trajectory.shape[0] != 1 or trajectory.shape[-1] != 3:
            raise ValueError("robot_flows must have shape (1,T,Nr,3)")
        if (isinstance(endpoint, bool) or not isinstance(endpoint, int)
                or not 1 <= endpoint < trajectory.shape[1]):
            raise ValueError("endpoint must index a future frame within the model horizon")
        with torch.inference_mode():
            output = self.model(batch, training=False)
            if output.get("_has_nan_outputs", False):
                return Evaluation(0.0, feasible=False)
            flow = output["scene_flows"]
            if (flow.ndim != 4 or flow.shape[0] != 1 or flow.shape[-1] != 3
                    or flow.shape[1] != trajectory.shape[1]):
                raise ValueError("scene_flows must have shape (1,T,Ns,3)")
            if not torch.isfinite(flow[:, :endpoint + 1]).all():
                return Evaluation(0.0, feasible=False)
            return self.score(prefix, output, batch, endpoint)


class CorrespondingPointGoal:
    """Mean endpoint distance to corresponding target points in scene units.

    target_points: (Ns,3), in the same coordinates and ordering as scene_flows.
    point_mask: (Ns,) bool, selecting the manipulated object's observed points.
    This is a ranking heuristic, not a proven lower bound or collision checker.
    The model's scene_flows are absolute coordinates; do NOT add them to input
    points. No confidence-to-probability conversion is performed.
    """

    def __init__(self, target_points, point_mask, tolerance=0.01, step_cost=0.0):
        if target_points.ndim != 2 or target_points.shape[-1] != 3:
            raise ValueError("target_points must have shape (Ns,3)")
        if point_mask.shape != target_points.shape[:1] or point_mask.dtype != torch.bool:
            raise ValueError("point_mask must be a boolean tensor of shape (Ns,)")
        if point_mask.device != target_points.device:
            raise ValueError("target_points and point_mask must share a device")
        if not point_mask.any() or not torch.isfinite(target_points[point_mask]).all():
            raise ValueError("Select at least one point with finite target coordinates")
        if any(not math.isfinite(v) or v < 0 for v in (tolerance, step_cost)):
            raise ValueError("tolerance and step_cost must be finite and nonnegative")
        self.target = target_points.detach().clone()
        self.mask = point_mask.detach().clone()
        self.tolerance = tolerance
        self.step_cost = step_cost

    def __call__(self, prefix, output, batch, endpoint):
        points = output["scene_flows"][0, endpoint]
        if points.shape != self.target.shape:
            raise ValueError("Prediction and target point shapes must match")
        mask = self.mask.to(points.device)
        exists = batch["scene_exists"][0, 0].to(points.device).bool()
        if exists.shape != mask.shape:
            raise ValueError("scene_exists must match the scene point count")
        if not exists[mask].all():
            return Evaluation(0.0, feasible=False)
        distance = torch.linalg.vector_norm(
            points[mask] - self.target.to(points)[mask], dim=-1
        ).mean().item()
        return Evaluation(distance, path_cost=len(prefix) * self.step_cost,
                          reached_goal=distance <= self.tolerance)
