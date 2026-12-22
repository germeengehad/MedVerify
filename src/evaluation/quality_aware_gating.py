from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[2]
INPUT_DIR = PROJECT_DIR / "results/encoded_splits"
OUTPUT_DIR = PROJECT_DIR / "results/quality_aware_gating"

SPLITS = ["train", "validation", "test"]


def is_text_available(row):
    status = str(row.get("text_status", "")).strip()

    return (
        status in ["Present", "Absent"]
        and row.get("text_available", 0) == 1
    )


def apply_gate(row, threshold):
    image_score = row["image_mean"]
    sharpness = row["sharpness"]

    image_available = pd.notna(image_score)
    quality_available = pd.notna(sharpness)
    text_available = is_text_available(row)

    if not image_available:
        image_gate = "Image Missing"
        usable_image = False

    elif not quality_available:
        image_gate = "Quality Unavailable"
        usable_image = False

    elif sharpness < threshold:
        image_gate = "Rejected - Low Sharpness"
        usable_image = False

    else:
        image_gate = "Accepted"
        usable_image = True

    if usable_image and text_available:
        evidence_status = "Both Modalities Available"

    elif usable_image and not text_available:
        evidence_status = "Image Only"

    elif not usable_image and text_available:
        evidence_status = "Text Only"

    else:
        evidence_status = "Abstain - Insufficient Evidence"

    return pd.Series({
        "image_gate": image_gate,
        "evidence_status": evidence_status,
        "usable_image_score": image_score if usable_image else None,
        "text_evidence_status": (
            row["text_status"] if text_available else "Not Available"
        )
    })


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(INPUT_DIR / "train.csv")

    # Calculate thresholds at report level, not finding-row level.
    # Each report contributes exactly one sharpness value.
    report_quality = (
        train[["report_id", "sharpness"]]
        .drop_duplicates(subset="report_id")
    )

    valid_sharpness = report_quality["sharpness"].dropna()
    valid_sharpness = valid_sharpness[valid_sharpness >= 0]

    q10 = float(valid_sharpness.quantile(0.10))
    q25 = float(valid_sharpness.quantile(0.25))

    print("\n========== TRAINING QUALITY THRESHOLDS ==========")
    print(f"Q10 threshold: {q10:.4f}")
    print(f"Q25 threshold: {q25:.4f}")

    for split in SPLITS:
        df = pd.read_csv(INPUT_DIR / f"{split}.csv")

        q10_results = df.apply(
            lambda row: apply_gate(row, q10),
            axis=1
        )

        q25_results = df.apply(
            lambda row: apply_gate(row, q25),
            axis=1
        )

        df["image_gate_q10"] = q10_results["image_gate"]
        df["evidence_status_q10"] = q10_results["evidence_status"]
        df["usable_image_score_q10"] = (
            q10_results["usable_image_score"]
        )

        df["image_gate_q25"] = q25_results["image_gate"]
        df["evidence_status_q25"] = q25_results["evidence_status"]
        df["usable_image_score_q25"] = (
            q25_results["usable_image_score"]
        )

        output_path = OUTPUT_DIR / f"{split}.csv"
        df.to_csv(output_path, index=False)

        print(f"\n========== {split.upper()} ==========")

        print("\nQ10 evidence coverage:")
        print(df["evidence_status_q10"].value_counts())

        print("\nQ10 image gate:")
        print(df["image_gate_q10"].value_counts())

        print("\nQ25 evidence coverage:")
        print(df["evidence_status_q25"].value_counts())

        print("\nSaved to:", output_path)

    print("\nQuality-aware evidence gating completed.")


if __name__ == "__main__":
    main()
