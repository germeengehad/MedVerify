from pathlib import Path
import pandas as pd
import numpy as np
import cv2
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parents[2]

MANIFEST = PROJECT_DIR / "data/processed/iu_xray_manifest.csv"
OUTPUT = PROJECT_DIR / "results/image_quality.csv"


def assess_image_quality(image_path):

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        return None

    height, width = image.shape

    return {
        "brightness": float(np.mean(image)),
        "contrast": float(np.std(image)),
        "sharpness": float(cv2.Laplacian(
            image, cv2.CV_64F
        ).var()),
        "width": width,
        "height": height
    }


def main():

    df = pd.read_csv(MANIFEST)

    image_df = df[["image_id", "image_path"]].drop_duplicates()

    results = []

    for _, row in tqdm(
        image_df.iterrows(),
        total=len(image_df),
        desc="Assessing image quality"
    ):

        quality = assess_image_quality(
            PROJECT_DIR / row["image_path"]
        )

        if quality is not None:
            results.append({
                "image_id": row["image_id"],
                **quality
            })

    quality_df = pd.DataFrame(results)

    quality_df.to_csv(OUTPUT, index=False)

    print("\n========== IMAGE QUALITY SUMMARY ==========")
    print("Images:", len(quality_df))
    print(quality_df.describe().round(3))

    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    main()