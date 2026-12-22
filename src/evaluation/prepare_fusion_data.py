from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT = PROJECT_DIR / "results/baseline_with_quality.csv"
OUTPUT = PROJECT_DIR / "results/fusion_dataset.csv"


def main():

    df = pd.read_csv(INPUT)

    fusion_df = (
        df.groupby(["report_id", "pathology"])
        .agg(
            text_status=("text_status", "first"),

            image_mean=("image_score", "mean"),
            image_max=("image_score", "max"),
            image_std=("image_score", "std"),

            brightness=("brightness", "mean"),
            contrast=("contrast", "mean"),
            sharpness=("sharpness", "mean"),

            brightness_std=("brightness", "std"),
            contrast_std=("contrast", "std"),
            sharpness_std=("sharpness", "std"),

            num_images=("image_id", "nunique")
        )
        .reset_index()
    )

    std_columns = [
        "image_std",
        "brightness_std",
        "contrast_std",
        "sharpness_std"
    ]

    fusion_df[std_columns] = (
        fusion_df[std_columns].fillna(0)
    )

    fusion_df.to_csv(OUTPUT, index=False)

    print("\n========== FUSION DATASET ==========")

    print("Reports:", fusion_df["report_id"].nunique())
    print("Rows:", len(fusion_df))

    print("\nColumns:")
    print(fusion_df.columns.tolist())

    print("\nMissing values:")
    print(fusion_df.isna().sum())

    print("\nSample:")
    print(fusion_df.head(10).to_string(index=False))

    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    main()