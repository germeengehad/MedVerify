import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_DIR / "src/models"))

from image_model import ChestXRayModel
from text_model import analyze_report


PATHOLOGY_MAPPING = {
    "Edema": "Edema",
    "Consolidation": "Consolidation",
    "Effusion": "Effusion",
    "Pneumothorax": "Pneumothorax",
    "Cardiomegaly": "Cardiomegaly",
    "Infiltration": "Infiltration",
    "Pneumonia": "Pneumonia",
    "Atelectasis": "Atelectasis"
}


def compare_evidence(report_id):

    manifest_path = (
        PROJECT_DIR / "data/processed/iu_xray_manifest.csv"
    )

    df = pd.read_csv(manifest_path)

    report = df[df["report_id"] == report_id]

    if report.empty:
        raise ValueError(f"Report {report_id} not found")

    first_row = report.iloc[0]

    report_text = (
        str(first_row["findings"]) + " " +
        str(first_row["impression"])
    )

    print("\nLoading image model...")
    image_model = ChestXRayModel()

    text_results = analyze_report(report_text)

    all_image_results = []

    for _, row in report.iterrows():

        print(f"\nAnalyzing image: {row['image_id']}")

        image_results = dict(
            image_model.predict(
                str(PROJECT_DIR / row["image_path"])
            )
        )

        all_image_results.append(image_results)

    print("\n========== MULTIMODAL EVIDENCE ==========")

    rows = []

    for pathology, text_status in text_results.items():

        image_scores = [
            results.get(pathology, None)
            for results in all_image_results
        ]

        available_scores = [
            score for score in image_scores
            if score is not None
        ]

        image_score = (
            sum(available_scores) / len(available_scores)
            if available_scores else None
        )

        if image_score is None:
            image_status = "Unavailable"
        elif image_score >= 0.5:
            image_status = "High Model Score"
        else:
            image_status = "Low Model Score"

        if text_status == "Not Mentioned":
            comparison = "Insufficient Text Evidence"

        elif (
            (text_status == "Present" and image_score is not None
             and image_score >= 0.5)
            or
            (text_status == "Absent" and image_score is not None
             and image_score < 0.5)
        ):
            comparison = "Agreement"

        else:
            comparison = "Potential Disagreement"

        rows.append({
            "Pathology": pathology,
            "Text Evidence": text_status,
            "Image Mean Score": image_score,
            "Image Evidence": image_status,
            "Comparison": comparison
        })

    results_df = pd.DataFrame(rows)

    print(results_df.to_string(index=False))

    return results_df


if __name__ == "__main__":

    compare_evidence(1)