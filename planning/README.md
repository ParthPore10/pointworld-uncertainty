# Heuristic action search

This module proposes action sequences. It does not execute robot commands or
implement POMDP belief updates. It requires no changes to model training.

From the repository root:

```bash
python -m examples.heuristic_search
python -m unittest discover -s tests -v
```

The example uses toy scalar dynamics and runs without a checkpoint. The adapter
tests use CPU PyTorch and a fake model matching PointWorld's forward interface.

## Search contract

`beam_search(propose_actions, evaluate, config)` expands finite action proposals
and retains `beam_width` prefixes per depth, ranked by:

`path_cost + heuristic_weight * heuristic + risk_weight * risk`

`evaluate(prefix)` returns an `Evaluation`. All costs describe the entire prefix,
must be finite and nonnegative, and should have compatible scales after weighting.
Infeasible or numerically invalid predictions are discarded. The heuristic can be
replaced by a learned value model later. Beam pruning and early goal termination
mean the result is neither complete nor guaranteed optimal.

Results report `goal`, `horizon`, `budget`, or `no_feasible_plan`. Inspect the
status before using `first_action`; a budget result may contain a shorter prefix
or no action. An empty/dead-end frontier returns no plan. Goals are selected from
the first layer containing one. Ties follow proposal order. Only execute the
first control through your controller, then observe and search again.

## Connecting an existing PointWorld model

```python
from planning import SearchConfig, beam_search
from planning.pointworld import CorrespondingPointGoal, PointWorldEvaluator

model.eval()
goal = CorrespondingPointGoal(target_points, object_point_mask,
                              tolerance=0.01, step_cost=0.001)
evaluate = PointWorldEvaluator(model, build_batch, goal)
result = beam_search(propose_actions, evaluate,
                     SearchConfig(horizon=3, beam_width=4, max_evaluations=64))
```

`build_batch(prefix)` is robot-specific and must be supplied by the caller. Return
`(batch, endpoint_index)` using the existing dataset/model input schema, including
scene features, scene positions/masks, robot positions/features/masks, domain and
any encoder inputs. Convert controls to robot point trajectories using your robot
kinematics. Always start from the same current observation. Include frame zero,
pad with valid hold controls to the checkpoint's trained temporal horizon, and
return the last unpadded future frame index. The search horizon counts actions;
the model horizon counts frames. Reject or stop proposing prefixes that cannot
fit. Padding is part of model conditioning and can influence earlier predictions.

PointWorld's `scene_flows` output contains absolute positions, not incremental
displacements. The supplied heuristic computes mean distance to corresponding
target points, restricted to the selected object's initially valid points. Targets
must use the same coordinate frame, units, and point ordering. Mean distance is
only a task surrogate; it does not guarantee every point reaches its target.

For constraints or uncertainty, provide your own score callback with signature
`score(prefix, output, batch, endpoint) -> Evaluation`. Check all prefix frames
for collisions and other constraints, not just the endpoint. Set `feasible=False`
for rejected trajectories. The provided goal scorer does not check collisions.
`risk` is an optional penalty and defaults to zero weight. The model already has
a log-variance head; its normalized outputs and visualization confidence must not
be assumed to be calibrated physical uncertainty or collision probabilities.

Inference is sequential, under `torch.inference_mode()`, with one scene per call.
The adapter does not synthesize future RGB-D frames or recursively re-encode
predicted geometry. Full prefix predictions avoid requiring those unsupported
operations. Model errors propagate to the caller rather than becoming a silent
fallback action. Real checkpoint/GPU and robot integration validation are still
required; this initial implementation is the search component, not a controller.
