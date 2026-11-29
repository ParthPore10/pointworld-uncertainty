"""CPU toy pushing example: python -m examples.heuristic_search."""

from planning import Evaluation, SearchConfig, beam_search


def main():
    # A transparent toy dynamics model, not a PointWorld checkpoint prediction.
    start, target = 0.0, 3.0

    def evaluate(actions):
        position = start + sum(actions)
        distance = abs(target - position)
        return Evaluation(distance, path_cost=0.05 * len(actions),
                          reached_goal=distance < 0.01)

    result = beam_search(lambda prefix: (-1.0, 0.0, 1.0), evaluate,
                         SearchConfig(horizon=4, beam_width=3))
    print(f"Status: {result.status}; evaluations: {result.evaluations}")
    print(f"Proposed sequence: {result.best.actions if result.best else None}")
    print(f"First action: {result.first_action}")


if __name__ == "__main__":
    main()
