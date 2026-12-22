import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(
        description="Rebuild report-level image/text agreement results."
    )
    parser.add_argument(
        "--output",
        default="results_public/report_level_quality_agreement.csv"
    )
    args = parser.parse_args()

    prediction_path = ROOT / "results/full_frontal_baseline_predictions.csv"
    quality_path = ROOT / "results/image_quality.csv"
    output_path = Path(args.output)

    if not output_path.is_absolute():
        output_path = ROOT / output_path

    for path in [prediction_path, quality_path]:
        if not path.exists():
            raise FileNotFoundError(f"Missing input file: {path}")

    pred = pd.read_csv(prediction_path)
    quality = pd.read_csv(quality_path)

    required_pred = {
        "image_id", "report_id", "pathology",
        "text_status", "image_score"
    }
    required_quality = {
        "image_id", "brightness", "contrast", "sharpness"
    }

    if not required_pred.issubset(pred.columns):
        raise ValueError(
            f"Missing prediction columns: {required_pred - set(pred.columns)}"
        )

    if not required_quality.issubset(quality.columns):
        raise ValueError(
            f"Missing quality columns: {required_quality - set(quality.columns)}"
        )

    if quality["image_id"].duplicated().any():
        raise ValueError("Duplicate image_id values in quality data.")

    df = pred.merge(
        quality[["image_id", "brightness", "contrast", "sharpness"]],
        on="image_id",
        how="left",
        validate="many_to_one"
    )

    status_counts = (
        df.groupby(["report_id", "pathology"])["text_status"]
        .nunique(dropna=False)
    )
    conflicting_groups = int((status_counts > 1).sum())

    if conflicting_groups:
        raise ValueError(
            f"Found {conflicting_groups} report-pathology groups "
            "with conflicting text_status values."
        )

    report = (
        df.groupby(["report_id", "pathology"], as_index=False)
        .agg(
            text_status=("text_status", "first"),
            image_score=("image_score", "mean"),
            brightness=("brightness", "mean"),
            contrast=("contrast", "mean"),
            sharpness=("sharpness", "mean"),
            num_images=("image_id", "nunique")
        )
    )

    labelled = report[
        report["text_status"].isin(["Present", "Absent"])
    ].copy()

    labelled["text_label"] = (
        labelled["text_status"] == "Present"
    ).astype(int)

    labelled["image_label"] = (
        labelled["image_score"] >= 0.5
    ).astype(int)

    labelled["agreement"] = (
        labelled["image_label"] == labelled["text_label"]
    ).astype(int)

    labelled["error"] = 1 - labelled["agreement"]

    labelled["sharpness_bin"] = pd.qcut(
        labelled["sharpness"],
        q=4,
        labels=["Q1_low", "Q2", "Q3", "Q4_high"],
        duplicates="drop"
    )

    columns = [
        "report_id", "pathology", "text_status", "image_score",
        "brightness", "contrast", "sharpness", "num_images",
        "text_label", "image_label", "agreement", "error",
        "sharpness_bin"
    ]
    labelled = labelled[columns]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    labelled.to_csv(output_path, index=False)

    print("Report-level agreement table created.")
    print(f"Output: {output_path}")
    print(f"All report-pathology rows: {len(report)}")
    print(f"Explicitly labelled rows: {len(labelled)}")
    print(f"Unique labelled reports: {labelled.report_id.nunique()}")
    print(f"Agreement: {labelled.agreement.mean():.6f}")
    print(f"Disagreement: {labelled.error.mean():.6f}")


if __name__ == "__main__":
    main()
