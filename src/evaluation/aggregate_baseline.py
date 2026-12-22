from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT = PROJECT_DIR / "results/baseline_predictions.csv"
OUTPUT = PROJECT_DIR / "results/report_level_baseline.csv"


def aggregate_results():

    df = pd.read_csv(INPUT)

    report_level = (
        df.groupby(["report_id", "pathology"])
        .agg(
            text_status=("text_status", "first"),
            image_mean=("image_score", "mean"),
            image_max=("image_score", "max"),
            image_min=("image_score", "min"),
            image_std=("image_score", "std"),
            num_images=("image_id", "nunique")
        )
        .reset_index()
    )

    report_level["image_std"] = (
        report_level["image_std"].fillna(0)
    )

    report_level.to_csv(OUTPUT, index=False)

    print("\n========== REPORT-LEVEL BASELINE ==========")
    print("Reports:", report_level["report_id"].nunique())
    print("Rows:", len(report_level))

    print("\nText status distribution:")
    print(report_level["text_status"].value_counts())

    print("\nImage score statistics:")
    print(
        report_level[
            ["image_mean", "image_max", "image_min", "image_std"]
        ].describe().round(4)
    )

    print("\nAverage image variability:")
    print(
        report_level.groupby("pathology")["image_std"]
        .mean()
        .round(4)
    )

    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    aggregate_results()