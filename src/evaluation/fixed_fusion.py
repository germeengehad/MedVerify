from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_DIR / "results/encoded_splits"
OUTPUT_DIR = PROJECT_DIR / "results/fixed_fusion"

IMAGE_WEIGHT = 0.5
TEXT_WEIGHT = 0.5


def calculate_fusion(row):

    image_score = row["image_mean"]
    text_score = row["text_evidence"]

    if pd.isna(text_score):
        return image_score

    return (
        IMAGE_WEIGHT * image_score
        + TEXT_WEIGHT * text_score
    )


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in ["train", "validation", "test"]:

        df = pd.read_csv(INPUT_DIR / f"{split}.csv")

        df["fixed_fusion_score"] = df.apply(
            calculate_fusion,
            axis=1
        )

        df.to_csv(
            OUTPUT_DIR / f"{split}.csv",
            index=False
        )

        print(f"\n========== {split.upper()} ==========")

        print(
            df[
                [
                    "pathology",
                    "text_status",
                    "image_mean",
                    "text_evidence",
                    "fixed_fusion_score"
                ]
            ].head(10).to_string(index=False)
        )

        print(
            "\nMean fusion score:",
            round(df["fixed_fusion_score"].mean(), 4)
        )

    print("\nFixed Fusion completed.")


if __name__ == "__main__":
    main()