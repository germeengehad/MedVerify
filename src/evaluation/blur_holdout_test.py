from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parents[2]

MANIFEST = PROJECT_DIR / "data/processed/iu_xray_manifest.csv"
QUALITY = PROJECT_DIR / "results/image_quality.csv"

TRAIN_SPLIT = PROJECT_DIR / "results/splits/train.csv"
TEST_SPLIT = PROJECT_DIR / "results/splits/test.csv"

OUTPUT = PROJECT_DIR / "results/blur_holdout_test.csv"
SUMMARY_OUTPUT = PROJECT_DIR / "results/blur_holdout_summary.csv"

BLUR_LEVELS = {
    "original": None,
    "mild": (5, 1.5),
    "moderate": (9, 3),
    "severe": (15, 5)
}


def calculate_sharpness(image):
    return float(cv2.Laplacian(image, cv2.CV_64F).var())


def main():

    manifest = pd.read_csv(MANIFEST)
    quality = pd.read_csv(QUALITY)

    train = pd.read_csv(TRAIN_SPLIT)
    test = pd.read_csv(TEST_SPLIT)

    train_reports = set(train["report_id"].astype(str))
    test_reports = set(test["report_id"].astype(str))

    assert train_reports.isdisjoint(test_reports), \
        "ERROR: Train/Test report overlap!"

    manifest["report_id"] = manifest["report_id"].astype(str)

    # Individual training images only
    train_images = manifest[
        manifest["report_id"].isin(train_reports)
    ][["report_id", "image_id", "image_path"]].drop_duplicates(
        subset="image_id"
    )

    # Individual held-out test images only
    test_images = manifest[
        manifest["report_id"].isin(test_reports)
    ][["report_id", "image_id", "image_path"]].drop_duplicates(
        subset="image_id"
    )

    # Merge original sharpness measurements
    train_images = train_images.merge(
        quality[["image_id", "sharpness"]],
        on="image_id",
        how="left"
    )

    test_images = test_images.merge(
        quality[["image_id", "sharpness"]],
        on="image_id",
        how="left"
    )

    assert train_images["sharpness"].notna().all()
    assert test_images["sharpness"].notna().all()

    # Thresholds learned ONLY from training images
    q10 = train_images["sharpness"].quantile(0.10)
    q25 = train_images["sharpness"].quantile(0.25)

    thresholds = {
        "Q10": q10,
        "Q25": q25
    }

    print("\n========== DATA SPLIT ==========")
    print("Train reports:", len(train_reports))
    print("Train images:", len(train_images))
    print("Test reports:", len(test_reports))
    print("Test images:", len(test_images))

    print("\n========== TRAIN-ONLY THRESHOLDS ==========")
    for name, value in thresholds.items():
        print(f"{name}: {value:.4f}")

    results = []

    for _, row in tqdm(
        test_images.iterrows(),
        total=len(test_images),
        desc="Testing held-out images"
    ):

        path = PROJECT_DIR / row["image_path"]

        image = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            print("Warning: Could not read", path)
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

            sharpness = calculate_sharpness(processed)

            for threshold_name, threshold in thresholds.items():

                results.append({
                    "report_id": row["report_id"],
                    "image_id": row["image_id"],
                    "blur_level": level,
                    "sharpness": sharpness,
                    "threshold_name": threshold_name,
                    "threshold": threshold,
                    "accepted": sharpness >= threshold
                })

    result_df = pd.DataFrame(results)

    if result_df.empty:
        raise RuntimeError("No test results were generated.")

    result_df.to_csv(OUTPUT, index=False)

    summary = (
        result_df.groupby(["threshold_name", "blur_level"])
        .agg(
            images=("image_id", "nunique"),
            accepted=("accepted", "sum"),
            mean_sharpness=("sharpness", "mean"),
            median_sharpness=("sharpness", "median")
        )
        .reset_index()
    )

    summary["rejected"] = (
        summary["images"] - summary["accepted"]
    )

    summary["rejection_rate_percent"] = (
        summary["rejected"] / summary["images"] * 100
    )

    summary.to_csv(SUMMARY_OUTPUT, index=False)

    print("\n========== HELD-OUT BLUR RESULTS ==========")
    print(summary.round(3).to_string(index=False))

    print("\nSaved detailed results:", OUTPUT)
    print("Saved summary:", SUMMARY_OUTPUT)


if __name__ == "__main__":
    main()
