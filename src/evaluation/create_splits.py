from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT = PROJECT_DIR / "results/fusion_dataset.csv"
OUTPUT_DIR = PROJECT_DIR / "results/splits"

SEED = 42


def main():

    df = pd.read_csv(INPUT)

    report_ids = df["report_id"].drop_duplicates()

    train_ids, temp_ids = train_test_split(
        report_ids,
        test_size=0.4,
        random_state=SEED
    )

    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=0.5,
        random_state=SEED
    )

    splits = {
        "train": train_ids,
        "validation": val_ids,
        "test": test_ids
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, ids in splits.items():

        split_df = df[df["report_id"].isin(ids)]

        split_df.to_csv(
            OUTPUT_DIR / f"{name}.csv",
            index=False
        )

        print(
            f"{name}: {len(ids)} reports, "
            f"{len(split_df)} rows"
        )

    print("\nChecking report overlap:")

    for a, ids_a in splits.items():
        for b, ids_b in splits.items():

            if a < b:
                overlap = set(ids_a) & set(ids_b)

                print(f"{a} vs {b}: {len(overlap)} overlapping reports")


if __name__ == "__main__":
    main()
