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

OUTPUT_DIR = PROJECT_DIR / "results/noise_contrast"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DETAIL_OUTPUT = OUTPUT_DIR / "noise_contrast_detailed.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "noise_contrast_summary.csv"

RANDOM_SEED = 42

NOISE_LEVELS = {
    "original": 0,
    "mild": 5,
    "moderate": 15,
    "severe": 30
}

CONTRAST_LEVELS = {
    "original": 1.0,
    "mild": 0.75,
    "moderate": 0.50,
    "severe": 0.25
}


def calculate_sharpness(image):
    return float(cv2.Laplacian(image, cv2.CV_64F).var())


def add_gaussian_noise(image, sigma, rng):
    if sigma == 0:
        return image.copy()

    noise = rng.normal(
        loc=0,
        scale=sigma,
        size=image.shape
    )

    noisy = image.astype(np.float32) + noise

    return np.clip(noisy, 0, 255).astype(np.uint8)


def reduce_contrast(image, factor):
    if factor == 1.0:
        return image.copy()

    mean = float(np.mean(image))

    adjusted = (
        mean + factor * (image.astype(np.float32) - mean)
    )

    return np.clip(adjusted, 0, 255).astype(np.uint8)


def main():
    manifest = pd.read_csv(MANIFEST)
    quality = pd.read_csv(QUALITY)

    train = pd.read_csv(TRAIN_SPLIT)
    test = pd.read_csv(TEST_SPLIT)

    train_reports = set(train["report_id"].astype(str))
    test_reports = set(test["report_id"].astype(str))

    assert train_reports.isdisjoint(test_reports), (
        "Train/Test report overlap detected!"
    )

    manifest["report_id"] = manifest["report_id"].astype(str)

    train_images = (
        manifest[
            manifest["report_id"].isin(train_reports)
        ][["report_id", "image_id", "image_path"]]
        .drop_duplicates(subset="image_id")
    )

    test_images = (
        manifest[
            manifest["report_id"].isin(test_reports)
        ][["report_id", "image_id", "image_path"]]
        .drop_duplicates(subset="image_id")
    )

    train_images = train_images.merge(
        quality[["image_id", "sharpness"]],
        on="image_id",
        how="left"
    )

    assert train_images["sharpness"].notna().all()

    # Thresholds are learned from training images only.
    thresholds = {
        "Q10": float(train_images["sharpness"].quantile(0.10)),
        "Q25": float(train_images["sharpness"].quantile(0.25))
    }

    print("\n========== DATA SPLIT ==========")
    print("Train reports:", len(train_reports))
    print("Train images:", len(train_images))
    print("Test reports:", len(test_reports))
    print("Test images:", len(test_images))

    print("\n========== TRAIN-ONLY THRESHOLDS ==========")
    for name, value in thresholds.items():
        print(f"{name}: {value:.4f}")

    rng = np.random.default_rng(RANDOM_SEED)
    results = []

    for _, row in tqdm(
        test_images.iterrows(),
        total=len(test_images),
        desc="Testing noise and contrast"
    ):
        image_path = PROJECT_DIR / row["image_path"]

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise RuntimeError(
                f"Could not read image: {image_path}"
            )

        original_sharpness = calculate_sharpness(image)

        scenarios = []

        for level, sigma in NOISE_LEVELS.items():
            processed = add_gaussian_noise(image, sigma, rng)

            scenarios.append((
                "Gaussian Noise",
                level,
                processed
            ))

        for level, factor in CONTRAST_LEVELS.items():
            processed = reduce_contrast(image, factor)

            scenarios.append((
                "Contrast Reduction",
                level,
                processed
            ))

        for corruption_type, level, processed in scenarios:
            sharpness = calculate_sharpness(processed)

            for threshold_name, threshold in thresholds.items():
                accepted = sharpness >= threshold

                results.append({
                    "report_id": row["report_id"],
                    "image_id": row["image_id"],
                    "corruption_type": corruption_type,
                    "severity": level,
                    "sharpness": sharpness,
                    "original_sharpness": original_sharpness,
                    "sharpness_change_percent": (
                        (sharpness - original_sharpness)
                        / (original_sharpness + 1e-8)
                        * 100
                    ),
                    "threshold_name": threshold_name,
                    "threshold": threshold,
                    "accepted": accepted
                })

    result_df = pd.DataFrame(results)

    if result_df.empty:
        raise RuntimeError("No results generated.")

    result_df.to_csv(DETAIL_OUTPUT, index=False)

    summary = (
        result_df.groupby(
            ["corruption_type", "severity", "threshold_name"]
        )
        .agg(
            images=("image_id", "nunique"),
            mean_sharpness=("sharpness", "mean"),
            median_sharpness=("sharpness", "median"),
            mean_sharpness_change_percent=(
                "sharpness_change_percent", "mean"
            ),
            accepted=("accepted", "sum")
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

    print("\n========== NOISE & CONTRAST RESULTS ==========")
    print(summary.round(3).to_string(index=False))

    print("\nSaved detailed results:", DETAIL_OUTPUT)
    print("Saved summary:", SUMMARY_OUTPUT)


if __name__ == "__main__":
    main()
