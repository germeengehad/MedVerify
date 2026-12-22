from pathlib import Path
import pandas as pd
import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]

MANIFEST = PROJECT_DIR / "data/processed/iu_xray_manifest.csv"
OUTPUT = PROJECT_DIR / "results/corruption_test.csv"

LIMIT = 10


def main():

    df = pd.read_csv(MANIFEST)

    image_df = (
        df[["image_id", "image_path"]]
        .drop_duplicates()
        .head(LIMIT)
    )

    results = []

    for _, row in image_df.iterrows():

        image_path = PROJECT_DIR / row["image_path"]

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            continue

        original_sharpness = cv2.Laplacian(
            image, cv2.CV_64F
        ).var()

        blurred = cv2.GaussianBlur(
            image,
            (15, 15),
            5
        )

        blurred_sharpness = cv2.Laplacian(
            blurred, cv2.CV_64F
        ).var()

        results.append({
            "image_id": row["image_id"],
            "original_sharpness": original_sharpness,
            "blurred_sharpness": blurred_sharpness,
            "sharpness_reduction": (
                1 - blurred_sharpness / (original_sharpness + 1e-8)
            )
        })

    result_df = pd.DataFrame(results)

    result_df.to_csv(OUTPUT, index=False)

    print("\n========== BLUR CORRUPTION TEST ==========")
    print(result_df.round(4).to_string(index=False))

    print("\nAverage sharpness reduction:")
    print(
        round(result_df["sharpness_reduction"].mean(), 4)
    )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
