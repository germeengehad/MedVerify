import argparse
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))

from models.image_model import ChestXRayModel
from models.text_model import analyze_report, PATHOLOGIES


MANIFEST = PROJECT / "data/processed/iu_xray_manifest.csv"
FRONTAL_FILE = PROJECT / "data/metadata/view_labels/frontal_final.csv"
LATERAL_FILE = PROJECT / "data/metadata/view_labels/lateral_final.csv"


def load_ids(path):
    values = pd.read_csv(path, header=None, dtype=str).iloc[:, 0]
    return set(
        values.astype(str).str.strip()
        .str.replace(r"^CXR", "", regex=True)
    )


def prepare_data():
    print("Loading manifest...")
    df = pd.read_csv(MANIFEST)

    frontal_ids = load_ids(FRONTAL_FILE)
    lateral_ids = load_ids(LATERAL_FILE)

    # Strict frontal: present in frontal list, absent from lateral list.
    strict_frontal_ids = frontal_ids - lateral_ids

    df["normalized_id"] = (
        df["image_id"].astype(str).str.replace(r"^CXR", "", regex=True)
    )

    df = df[df["normalized_id"].isin(strict_frontal_ids)].copy()
    df = df.drop_duplicates(subset=["image_id"])

    df["image_path"] = df["image_path"].apply(
        lambda p: PROJECT / str(p)
    )

    df = df[df["image_path"].apply(lambda p: p.is_file())].copy()

    print(f"Frontal IDs in metadata: {len(frontal_ids)}")
    print(f"Lateral IDs in metadata: {len(lateral_ids)}")
    print(f"Ambiguous IDs excluded: {len(frontal_ids & lateral_ids)}")
    print(f"Strict frontal images matched: {len(df)}")
    print(f"Reports represented: {df['report_id'].nunique()}")

    return df


def load_completed_images(output_path):
    if not output_path.exists():
        return set()

    old = pd.read_csv(output_path)

    if old.empty:
        return set()

    expected = set(PATHOLOGIES.keys())

    # An image is complete only if all eight findings were saved.
    counts = old.groupby("image_id")["pathology"].agg(
        lambda x: set(x)
    )

    completed = {
        image_id for image_id, findings in counts.items()
        if findings == expected
    }

    # Remove incomplete image records so they can be safely retried.
    clean = old[old["image_id"].isin(completed)]
    if len(clean) != len(old):
        clean.to_csv(output_path, index=False)

    return completed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--output",
        default="results/full_frontal_baseline_predictions.csv"
    )
    args = parser.parse_args()

    output_path = PROJECT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    errors_path = output_path.with_name(
        output_path.stem + "_errors.csv"
    )

    df = prepare_data()
    completed = load_completed_images(output_path)

    print(f"Already completed images: {len(completed)}")

    pending = df[~df["image_id"].isin(completed)].copy()

    if args.limit is not None:
        pending = pending.head(args.limit)

    print(f"Images remaining in this run: {len(pending)}")

    if pending.empty:
        print("Nothing to process.")
        return

    print("\nInitializing pretrained DenseNet121...")
    model = ChestXRayModel()

    start = time.time()
    processed = 0
    failed = 0

    for row in pending.itertuples(index=False):
        image_id = str(row.image_id)
        report_id = row.report_id
        image_path = Path(row.image_path)

        report_text = (
            str(row.findings or "") + " " +
            str(row.impression or "")
        )
        text_results = analyze_report(report_text)

        try:
            predictions = dict(model.predict(str(image_path)))

            records = []
            for pathology in PATHOLOGIES:
                if pathology not in predictions:
                    raise KeyError(
                        f"Missing model output for {pathology}"
                    )

                records.append({
                    "report_id": report_id,
                    "image_id": image_id,
                    "pathology": pathology,
                    "text_status": text_results[pathology],
                    "image_score": predictions[pathology]
                })

            result_df = pd.DataFrame(records)
            result_df.to_csv(
                output_path,
                mode="a",
                header=not output_path.exists(),
                index=False
            )

            processed += 1

        except Exception as exc:
            failed += 1
            error_record = pd.DataFrame([{
                "report_id": report_id,
                "image_id": image_id,
                "image_path": str(image_path),
                "error": repr(exc)
            }])

            error_record.to_csv(
                errors_path,
                mode="a",
                header=not errors_path.exists(),
                index=False
            )

            print(f"\nERROR on {image_id}: {exc}")

        if processed > 0 and processed % 25 == 0:
            elapsed = time.time() - start
            speed = processed / elapsed
            remaining = max(0, len(pending) - processed - failed)
            eta = remaining / speed if speed > 0 else 0

            print(
                f"Progress: {processed}/{len(pending)} "
                f"| Failed: {failed} "
                f"| Speed: {speed:.3f} images/sec "
                f"| ETA: {eta / 60:.1f} min",
                flush=True
            )

    elapsed = time.time() - start

    print("\n========== RUN SUMMARY ==========")
    print("Successfully processed:", processed)
    print("Failed:", failed)
    print(f"Elapsed: {elapsed / 60:.2f} minutes")
    print("Predictions:", output_path)
    print("Errors:", errors_path)


if __name__ == "__main__":
    main()
