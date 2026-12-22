from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT = PROJECT_DIR / "results/encoded_splits/train.csv"


def main():

    df = pd.read_csv(INPUT)

    features = [
        "brightness",
        "contrast",
        "sharpness",
        "image_std",
        "num_images"
    ]

    print("\n========== TRAIN QUALITY ANALYSIS ==========")

    for feature in features:

        print(f"\n{feature}")

        print(
            df[feature].describe(
                percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]
            ).round(4)
        )

    print("\nQuality by number of images:")

    print(
        df.groupby("num_images")[
            ["brightness", "contrast", "sharpness", "image_std"]
        ].mean().round(4)
    )


if __name__ == "__main__":
    main()
