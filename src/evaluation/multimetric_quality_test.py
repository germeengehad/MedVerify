from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parents[2]

MANIFEST = PROJECT_DIR / "data/processed/iu_xray_manifest.csv"
TRAIN_SPLIT = PROJECT_DIR / "results/splits/train.csv"
TEST_SPLIT = PROJECT_DIR / "results/splits/test.csv"

OUTPUT_DIR = PROJECT_DIR / "results/multimetric_quality"
DETAIL_OUTPUT = OUTPUT_DIR / "multimetric_detailed.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "multimetric_summary.csv"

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


def calculate_metrics(image):
    image_float = image.astype(np.float32)

    sharpness = float(cv2.Laplacian(image, cv2.CV_64F).var())
    contrast = float(np.std(image_float))

    median = cv2.medianBlur(image, 3).astype(np.float32)
    residual = image_float - median
    noise_indicator = float(np.mean(np.abs(residual)))

    return {
        "sharpness": sharpness,
        "contrast": contrast,
        "noise_indicator": noise_indicator
    }


def add_gaussian_noise(image, sigma, rng):
    if sigma == 0:
        return image.copy()

    noise = rng.normal(0, sigma, image.shape)
    noisy = image.astype(np.float32) + noise

    return np.clip(noisy, 0, 255).astype(np.uint8)


def reduce_contrast(image, factor):
    if factor == 1.0:
        return image.copy()

    mean = float(np.mean(image))
    adjusted = mean + factor * (image.astype(np.float32) - mean)

    return np.clip(adjusted, 0, 255).astype(np.uint8)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST)
    train = pd.read_csv(TRAIN_SPLIT)
    test = pd.read_csv(TEST_SPLIT)

    train_reports = set(train["report_id"].astype(str))
    test_reports = set(test["report_id"].astype(str))

    assert train_reports.isdisjoint(test_reports)

    manifest["report_id"] = manifest["report_id"].astype(str)

    train_images = (
        manifest[manifest["report_id"].isin(train_reports)]
        [["report_id", "image_id", "image_path"]]
        .drop_duplicates(subset="image_id")
    )

    test_images = (
        manifest[manifest["report_id"].isin(test_reports)]
        [["report_id", "image_id", "image_path"]]
        .drop_duplicates(subset="image_id")
    )

    print("\n========== DATA SPLIT ==========")
    print("Train reports:", len(train_reports))
    print("Train images:", len(train_images))
    print("Test reports:", len(test_reports))
    print("Test images:", len(test_images))

    train_metrics = []

    for _, row in tqdm(train_images.iterrows(), total=len(train_images)):
        image_path = PROJECT_DIR / row["image_path"]
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise RuntimeError(f"Cannot read: {image_path}")

        train_metrics.append(calculate_metrics(image))

    train_df = pd.DataFrame(train_metrics)

    thresholds = {
        "Q10": {
            "sharpness": float(train_df["sharpness"].quantile(0.10)),
            "contrast": float(train_df["contrast"].quantile(0.10)),
            "noise_indicator": float(train_df["noise_indicator"].quantile(0.90))
        },
        "Q25": {
            "sharpness": float(train_df["sharpness"].quantile(0.25)),
            "contrast": float(train_df["contrast"].quantile(0.25)),
            "noise_indicator": float(train_df["noise_indicator"].quantile(0.75))
        }
    }

    print("\n========== TRAIN-ONLY THRESHOLDS ==========")
    for name, values in thresholds.items():
        print(name, {k: round(v, 4) for k, v in values.items()})

    rng = np.random.default_rng(RANDOM_SEED)
    results = []

    for _, row in tqdm(test_images.iterrows(), total=len(test_images)):
        image_path = PROJECT_DIR / row["image_path"]
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise RuntimeError(f"Cannot read: {image_path}")

        scenarios = []

        for level, sigma in NOISE_LEVELS.items():
            scenarios.append((
                "Gaussian Noise",
                level,
                add_gaussian_noise(image, sigma, rng)
            ))

        for level, factor in CONTRAST_LEVELS.items():
            scenarios.append((
                "Contrast Reduction",
                level,
                reduce_contrast(image, factor)
            ))

        for corruption_type, severity, processed in scenarios:
            metrics = calculate_metrics(processed)

            for threshold_name, limits in thresholds.items():
                sharpness_ok = metrics["sharpness"] >= limits["sharpness"]
                contrast_ok = metrics["contrast"] >= limits["contrast"]
                noise_ok = metrics["noise_indicator"] <= limits["noise_indicator"]

                strategies = {
                    "Sharpness Only": sharpness_ok,
                    "Sharpness + Contrast": sharpness_ok and contrast_ok,
                    "Sharpness + Contrast + Noise": (
                        sharpness_ok and contrast_ok and noise_ok
                    )
                }

                for strategy, accepted in strategies.items():
                    results.append({
                        "report_id": row["report_id"],
                        "image_id": row["image_id"],
                        "corruption_type": corruption_type,
                        "severity": severity,
                        "threshold_name": threshold_name,
                        **metrics,
                        "strategy": strategy,
                        "accepted": accepted
                    })

    result_df = pd.DataFrame(results)
    result_df.to_csv(DETAIL_OUTPUT, index=False)

    summary = (
        result_df.groupby(
            ["corruption_type", "severity", "threshold_name", "strategy"]
        )
        .agg(
            images=("image_id", "nunique"),
            accepted=("accepted", "sum"),
            mean_sharpness=("sharpness", "mean"),
            mean_contrast=("contrast", "mean"),
            mean_noise_indicator=("noise_indicator", "mean")
        )
        .reset_index()
    )

    summary["rejected"] = summary["images"] - summary["accepted"]
    summary["rejection_rate_percent"] = (
        summary["rejected"] / summary["images"] * 100
    )

    summary.to_csv(SUMMARY_OUTPUT, index=False)

    print("\n========== MULTI-METRIC RESULTS ==========")
    print(summary.round(3).to_string(index=False))

    print("\nSaved detailed results:", DETAIL_OUTPUT)
    print("Saved summary:", SUMMARY_OUTPUT)


if __name__ == "__main__":
    main()
