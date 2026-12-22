from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
INPUT_DIR = PROJECT_DIR / "results/encoded_splits"
OUTPUT_DIR = PROJECT_DIR / "results/missing_modality"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def is_text_available(row):
    return (
        row["text_status"] in ["Present", "Absent"]
        and row["text_available"] == 1
    )


def apply_gate(row, threshold):
    image_available = pd.notna(row["image_mean"])
    quality_available = pd.notna(row["sharpness"])
    text_available = is_text_available(row)

    if not image_available:
        image_gate = "Image Missing"
        usable_image = False
    elif not quality_available:
        image_gate = "Quality Unavailable"
        usable_image = False
    elif row["sharpness"] < threshold:
        image_gate = "Rejected - Low Sharpness"
        usable_image = False
    else:
        image_gate = "Accepted"
        usable_image = True

    if usable_image and text_available:
        evidence_status = "Both Modalities Available"
    elif usable_image:
        evidence_status = "Image Only"
    elif text_available:
        evidence_status = "Text Only"
    else:
        evidence_status = "Abstain - Insufficient Evidence"

    return pd.Series({
        "image_gate": image_gate,
        "evidence_status": evidence_status
    })


def simulate_missing_modality(df, scenario):
    simulated = df.copy()

    if scenario in ["Missing Image", "Both Missing"]:
        image_columns = [
            "image_mean", "image_max", "image_std",
            "brightness", "contrast", "sharpness",
            "brightness_std", "contrast_std", "sharpness_std"
        ]
        simulated[image_columns] = float("nan")

    if scenario in ["Missing Text", "Both Missing"]:
        simulated["text_status"] = "Not Mentioned"
        simulated["text_evidence"] = float("nan")
        simulated["text_available"] = 0

    return simulated


def main():
    train = pd.read_csv(INPUT_DIR / "train.csv")

    # One quality value per report, avoiding repeated pathology rows.
    train_quality = (
        train[["report_id", "sharpness"]]
        .drop_duplicates(subset="report_id")["sharpness"]
        .dropna()
    )
    train_quality = train_quality[train_quality >= 0]

    thresholds = {
        "Q10": float(train_quality.quantile(0.10)),
        "Q25": float(train_quality.quantile(0.25))
    }

    test = pd.read_csv(INPUT_DIR / "test.csv")

    scenarios = [
        "Complete",
        "Missing Image",
        "Missing Text",
        "Both Missing"
    ]

    all_results = []
    summary_rows = []

    print("\n========== MISSING MODALITY EXPERIMENT ==========")
    print(f"Test reports: {test.report_id.nunique()}")
    print(f"Test rows: {len(test)}")
    print(f"Thresholds: {thresholds}")

    for scenario in scenarios:
        simulated = simulate_missing_modality(test, scenario)

        for threshold_name, threshold in thresholds.items():
            results = simulated.apply(
                lambda row: apply_gate(row, threshold),
                axis=1
            )

            output = simulated[["report_id", "pathology"]].copy()
            output["scenario"] = scenario
            output["threshold"] = threshold_name
            output["image_gate"] = results["image_gate"]
            output["evidence_status"] = results["evidence_status"]

            all_results.append(output)

            counts = output["evidence_status"].value_counts()

            for status, count in counts.items():
                summary_rows.append({
                    "scenario": scenario,
                    "threshold": threshold_name,
                    "evidence_status": status,
                    "row_count": int(count),
                    "row_percentage": round(
                        count / len(output) * 100, 2
                    ),
                    "total_reports": test.report_id.nunique()
                })

            print(f"\n--- {scenario} | {threshold_name} ---")
            print(counts.to_string())

    detailed = pd.concat(all_results, ignore_index=True)
    summary = pd.DataFrame(summary_rows)

    detailed.to_csv(
        OUTPUT_DIR / "missing_modality_detailed.csv",
        index=False
    )
    summary.to_csv(
        OUTPUT_DIR / "missing_modality_summary.csv",
        index=False
    )

    print("\nSaved:")
    print(OUTPUT_DIR / "missing_modality_detailed.csv")
    print(OUTPUT_DIR / "missing_modality_summary.csv")


if __name__ == "__main__":
    main()
