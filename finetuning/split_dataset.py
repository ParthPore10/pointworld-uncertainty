import json
import random

from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parents[1]

INVENTORY_PATH = (
    ROOT
    / "outputs/diagnostics"
    / "libero_dataset_inventory.json"
)

OUTPUT_DIR = (
    ROOT
    / "outputs/finetuning"
    / "splits"
)

SEED = 42

TRAIN_RATIO = 0.8

VAL_RATIO = 0.1

TEST_RATIO = 0.1


# Previously explored demonstrations must
# not appear in validation or testing.
FORCED_TRAIN = {
    (0, 0),
    (0, 10),
    (5, 20),
    (9, 40)
}


def load_inventory():

    if not INVENTORY_PATH.is_file():

        raise FileNotFoundError(
            INVENTORY_PATH
        )

    with open(INVENTORY_PATH, "r") as file:

        return json.load(file)


def demo_key(demo):

    return (
        demo["task_id"],
        demo["demo_id"]
    )


def split_task(task):

    task_id = task["task_id"]

    demonstrations = task["demonstrations"]

    num_demos = len(demonstrations)

    num_train = int(
        num_demos * TRAIN_RATIO
    )

    num_val = int(
        num_demos * VAL_RATIO
    )

    num_test = (
        num_demos
        - num_train
        - num_val
    )

    forced_train = [
        demo
        for demo in demonstrations
        if demo_key(demo) in FORCED_TRAIN
    ]

    remaining = [
        demo
        for demo in demonstrations
        if demo_key(demo) not in FORCED_TRAIN
    ]

    assert len(forced_train) <= num_train

    # Independent reproducible shuffle
    # for each task.
    rng = random.Random(
        SEED + task_id
    )

    rng.shuffle(remaining)

    train_remaining = (
        num_train - len(forced_train)
    )

    train = (
        forced_train
        + remaining[:train_remaining]
    )

    val = remaining[
        train_remaining:
        train_remaining + num_val
    ]

    test = remaining[
        train_remaining + num_val:
    ]

    assert len(train) == num_train

    assert len(val) == num_val

    assert len(test) == num_test

    return {
        "train": train,
        "val": val,
        "test": test
    }


def validate_splits(splits, inventory):

    train_keys = {
        demo_key(demo)
        for demo in splits["train"]
    }

    val_keys = {
        demo_key(demo)
        for demo in splits["val"]
    }

    test_keys = {
        demo_key(demo)
        for demo in splits["test"]
    }

    assert len(train_keys) == len(
        splits["train"]
    )

    assert len(val_keys) == len(
        splits["val"]
    )

    assert len(test_keys) == len(
        splits["test"]
    )

    # No demonstration-level overlap.
    assert train_keys.isdisjoint(val_keys)

    assert train_keys.isdisjoint(test_keys)

    assert val_keys.isdisjoint(test_keys)

    # Previously explored demonstrations
    # must remain in training.
    assert FORCED_TRAIN.issubset(
        train_keys
    )

    all_keys = (
        train_keys
        | val_keys
        | test_keys
    )

    expected_keys = {
        demo_key(demo)

        for task in inventory["tasks"]

        for demo in task["demonstrations"]
    }

    assert all_keys == expected_keys

    total_windows = sum(
        demo["num_windows"]

        for demos in splits.values()

        for demo in demos
    )

    assert total_windows == (
        inventory["summary"]["total_windows"]
    )

    print("\nSPLIT VALIDATION")

    print("-" * 60)

    print("Duplicate demonstrations: NONE")

    print("Train-validation overlap: NONE")

    print("Train-test overlap: NONE")

    print("Validation-test overlap: NONE")

    print("Previously explored demos: TRAIN ONLY")

    print("Dataset coverage: 100%")

    print("Temporal window coverage: 100%")


def build_sample_manifest(
    demonstrations,
    split_name
):

    samples = []

    for demo in demonstrations:

        task_id = demo["task_id"]

        demo_id = demo["demo_id"]

        for start_frame in demo["start_frames"]:

            relative_path = (
                Path("outputs/pointworld_samples")
                / f"task_{task_id:02d}"
                / f"demo_{demo_id:03d}"
                / f"sample_{start_frame:04d}.npz"
            )

            samples.append({

                "split": split_name,

                "task_id": task_id,

                "demo_id": demo_id,

                "start_frame": start_frame,

                "sample_id": (
                    f"libero_task{task_id}"
                    f"_demo{demo_id}"
                    f"_{start_frame}"
                ),

                "sample_path": str(
                    relative_path
                ),

                "frame_indices": [
                    start_frame + step * 2

                    for step in range(11)
                ]
            })

    return samples


def save_json(data, output_path):

    with open(output_path, "w") as file:

        json.dump(
            data,
            file,
            indent=4
        )

    print("Saved:", output_path)


def main():

    inventory = load_inventory()

    splits = {
        "train": [],
        "val": [],
        "test": []
    }

    print("\nLIBERO DATASET SPLITTING")

    print("=" * 75)

    for task in inventory["tasks"]:

        task_splits = split_task(task)

        for split_name in splits:

            splits[split_name].extend(
                task_splits[split_name]
            )

        print(
            f"Task {task['task_id']:02d} | "
            f"Train: {len(task_splits['train'])} | "
            f"Val: {len(task_splits['val'])} | "
            f"Test: {len(task_splits['test'])}"
        )

    validate_splits(
        splits,
        inventory
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary = {

        "seed": SEED,

        "split_strategy": (
            "task_stratified_demonstration_level"
        ),

        "forced_train_demonstrations": [
            list(key)
            for key in sorted(FORCED_TRAIN)
        ],

        "splits": {}
    }

    all_sample_ids = set()

    print("\nFINAL SPLIT STATISTICS")

    print("=" * 75)

    for split_name, demonstrations in splits.items():

        samples = build_sample_manifest(
            demonstrations,
            split_name
        )

        sample_ids = {
            sample["sample_id"]
            for sample in samples
        }

        assert len(sample_ids) == len(samples)

        assert all_sample_ids.isdisjoint(
            sample_ids
        )

        all_sample_ids.update(sample_ids)

        task_counts = Counter(
            demo["task_id"]
            for demo in demonstrations
        )

        summary["splits"][split_name] = {

            "demonstrations": len(
                demonstrations
            ),

            "samples": len(samples),

            "demonstrations_per_task": dict(
                sorted(task_counts.items())
            )
        }

        print(f"\n{split_name.upper()}")

        print(
            "Demonstrations:",
            len(demonstrations)
        )

        print(
            "Temporal windows:",
            len(samples)
        )

        save_json(

            demonstrations,

            OUTPUT_DIR
            / f"{split_name}_demonstrations.json"
        )

        save_json(

            samples,

            OUTPUT_DIR
            / f"{split_name}_samples.json"
        )

    assert len(all_sample_ids) == (
        inventory["summary"]["total_windows"]
    )

    summary["total_samples"] = len(
        all_sample_ids
    )

    save_json(
        summary,
        OUTPUT_DIR / "split_summary.json"
    )

    print("\nDATASET SPLITTING COMPLETED")


if __name__ == "__main__":

    main()