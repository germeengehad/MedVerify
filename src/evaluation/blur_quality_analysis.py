from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm


PROJECT_DIR = Path(__file__).resolve().parents[2]
MANIFEST = PROJECT_DIR / "data/processed/iu_xray_manifest.csv"
OUTPUT = PROJECT_DIR / "results/blur_quality_analysis.csv"

LIMIT = 100
SEED = 42

BLUR_LEVELS = {
    "original": None,
    "mild": (5, 1.5),
    "moderate": (9, 3),
    "severe": (15, 5)
}


def calculate_sharpness(image):
    return float(
        cv2.Laplacian(image, cv2.CV_64F).var()
    )


def main():
    df = pd.read_csv(MANIFEST)

    samples = (
        df[["image_id", "image_path"]]
        .drop_duplicates()
        .sample(n=LIMIT, random_state=SEED)
    )

    results = []

    for _, row in tqdm(
        samples.iterrows(),
        total=len(samples),
        desc="Testing blur levels"
    ):
        path = PROJECT_DIR / row["image_path"]

        image = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            continue

        for level, params in BLUR_LEVELS.items():

            if params is None:
                processed = image.copy()
            else:
                kernel, sigma = params

                processed = cv2.GaussianBlur(
                    image,
                    (kernel, kernel),
                    sigma
                )

            results.append({
                "image_id": row["image_id"],
                "blur_level": level,
                "sharpness": calculate_sharpness(processed)
            })

    result_df = pd.DataFrame(results)
    result_df.to_csv(OUTPUT, index=False)

    summary = result_df.groupby("blur_level")["sharpness"].agg(
        ["mean", "std", "median"]
    )

    original_mean = summary.loc["original", "mean"]

    summary["reduction_percent"] = (
        (original_mean - summary["mean"])
        / original_mean * 100
    )

    print("\n========== IMAGE QUALITY RESULTS ==========")
    print(summary.round(4))

    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    main()
