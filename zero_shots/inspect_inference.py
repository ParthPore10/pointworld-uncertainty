
import sys

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs/zero_shots"

FILES = [
    "eval.py",
    "pointworld/__init__.py",
    "pointworld/base.py",
    "pointworld/norm_stats.py",
    "pointworld/checkpoint_contract.py",
    "dataset_components/collate.py",
    "arguments.py",
    "planning/pointworld.py"
]


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = OUTPUT_DIR / "inference_source.txt"

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as output:

        for relative_path in FILES:

            path = ROOT / relative_path

            output.write("\n" + "=" * 80 + "\n")
            output.write(relative_path + "\n")
            output.write("=" * 80 + "\n\n")

            if not path.is_file():

                print("NOT FOUND:", relative_path)

                output.write("FILE NOT FOUND\n")

                continue

            source = path.read_text(
                encoding="utf-8"
            )

            output.write(source)
            output.write("\n")

            print("EXTRACTED:", relative_path)

    print("\nSource inspection completed.")
    print("Output:", output_path)


if __name__ == "__main__":
    main()
