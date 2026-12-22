from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_DIR / "results/encoded_splits"
OUTPUT_DIR = PROJECT_DIR / "results/quality_aware_fusion"

SPLITS = ["train", "validation", "test"]


def calculate_image_quality(sharpness, q_low, q_high):
    """
    Normalize log-sharpness using training-set percentiles.
    Returns an experimental image reliability score in [0, 1].
    """

    if pd.isna(sharpness) or sharpness < 0:
        return np.nan

    log_value = np.log1p(sharpness)

    if q_high <= q_low:
        return 0.0

    quality = (log_value - q_low) / (q_high - q_low)

    return float(np.clip(quality, 0.0, 1.0))


def quality_aware_fusion(row):

    image_score = row["image_mean"]
    text_score = row["text_evidence"]

    image_quality = row["image_quality"]
    text_available = row["text_available"]

    image_available = pd.notna(image_score)
    text_available = bool(text_available) and pd.notna(text_score)

    # Image modality weight
    image_weight = (
        image_quality if image_available
        and pd.notna(image_quality) else 0.0
    )

    # Text modality weight
    # This represents availability, not validated text confidence.
    text_weight = 1.0 if text_available else 0.0

    total_weight = image_weight + text_weight

    if total_weight == 0:
        return pd.Series({
            "quality_aware_score": np.nan,
            "image_weight": 0.0,
            "text_weight": 0.0,
            "fusion_status": "Abstain - Insufficient Evidence"
        })

    score = 0.0

    if image_available:
        score += image_weight * image_score

    if text_available:
        score += text_weight * text_score

    score /= total_weight

    return pd.Series({
        "quality_aware_score": score,
        "image_weight": image_weight / total_weight,
        "text_weight": text_weight / total_weight,
        "fusion_status": "Fused - Experimental"
    })


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Learn normalization limits from TRAINING DATA ONLY.
    train = pd.read_csv(INPUT_DIR / "train.csv")

    log_sharpness = np.log1p(
        train["sharpness"].dropna().clip(lower=0)
    )

    q_low = float(log_sharpness.quantile(0.10))
    q_high = float(log_sharpness.quantile(0.90))

    print("\n========== IMAGE QUALITY NORMALIZATION ==========")
    print(f"Training 10th percentile: {q_low:.4f}")
    print(f"Training 90th percentile: {q_high:.4f}")

    for split in SPLITS:

        df = pd.read_csv(INPUT_DIR / f"{split}.csv")

        df["image_quality"] = df["sharpness"].apply(
            lambda x: calculate_image_quality(
                x, q_low, q_high
            )
        )

        fusion_results = df.apply(
            quality_aware_fusion,
            axis=1
        )

        df = pd.concat([df, fusion_results], axis=1)

        output_path = OUTPUT_DIR / f"{split}.csv"
        df.to_csv(output_path, index=False)

        print(f"\n========== {split.upper()} ==========")

        print(
            df[
                [
                    "pathology",
                    "text_status",
                    "image_mean",
                    "image_quality",
                    "quality_aware_score",
                    "image_weight",
                    "text_weight",
                    "fusion_status"
                ]
            ].head(10).round(4).to_string(index=False)
        )

        print("\nFusion coverage:")
        print(df["fusion_status"].value_counts(dropna=False))

        print(
            "\nMean quality-aware score:",
            round(df["quality_aware_score"].mean(), 4)
        )

        print("Saved to:", output_path)

    print("\nQuality-Aware Fusion completed.")


if __name__ == "__main__":
    main()
