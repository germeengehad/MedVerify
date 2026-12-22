import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_DIR / "src/models"))

from image_model import ChestXRayModel
from text_model import analyze_report


def run_baseline(limit=50):

    manifest = pd.read_csv(
        PROJECT_DIR / "data/processed/iu_xray_manifest.csv"
    )

    # Keep reports with both text sections
    valid = manifest.dropna(
        subset=["findings", "impression"]
    )

    valid = valid[
        valid["findings"].str.strip().ne("") &
        valid["impression"].str.strip().ne("")
    ]

    # Select unique reports, not individual images
    report_ids = (
    valid["report_id"]
    .drop_duplicates()
    .sample(n=min(limit, valid["report_id"].nunique()),
            random_state=42)
)

    print("Loading DenseNet121...")
    image_model = ChestXRayModel()

    records = []

    for index, report_id in enumerate(report_ids, start=1):

        report = valid[valid["report_id"] == report_id]

        row = report.iloc[0]

        text = row["findings"] + " " + row["impression"]

        text_results = analyze_report(text)

        print(f"\n[{index}/{len(report_ids)}] Report {report_id}")

        for _, image_row in report.iterrows():

            image_path = PROJECT_DIR / image_row["image_path"]

            image_predictions = dict(
                image_model.predict(str(image_path))
            )

            for pathology, text_status in text_results.items():

                score = image_predictions.get(pathology)

                records.append({
                    "report_id": report_id,
                    "image_id": image_row["image_id"],
                    "pathology": pathology,
                    "text_status": text_status,
                    "image_score": score
                })

    results = pd.DataFrame(records)

    output_dir = PROJECT_DIR / "results"
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / "baseline_predictions.csv"

    results.to_csv(output_path, index=False)

    print("\n========== BASELINE SUMMARY ==========")
    print("Reports tested:", len(report_ids))
    print("Images tested:", results["image_id"].nunique())
    print("Prediction rows:", len(results))
    print("Saved to:", output_path)


if __name__ == "__main__":
    run_baseline(limit=50)