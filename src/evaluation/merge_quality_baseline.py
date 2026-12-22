from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]

BASELINE = PROJECT_DIR / "results/baseline_predictions.csv"
QUALITY = PROJECT_DIR / "results/image_quality.csv"

OUTPUT = PROJECT_DIR / "results/baseline_with_quality.csv"


def main():

    baseline = pd.read_csv(BASELINE)
    quality = pd.read_csv(QUALITY)

    merged = baseline.merge(
        quality,
        on="image_id",
        how="left"
    )

    print("\n========== QUALITY MERGE ==========")

    print("Baseline rows:", len(baseline))
    print("Merged rows:", len(merged))

    print("\nMissing quality values:")
    print(
        merged[
            ["brightness", "contrast", "sharpness"]
        ].isna().sum()
    )

    print("\nQuality statistics:")
    print(
        merged[
            ["brightness", "contrast", "sharpness"]
        ].describe().round(3)
    )

    merged.to_csv(OUTPUT, index=False)

    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    main()