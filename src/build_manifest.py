from pathlib import Path
import pandas as pd
from data_loader import load_reports

PROJECT_DIR = Path(__file__).resolve().parent.parent

IMAGE_DIR = PROJECT_DIR / "data/raw/iu_xray/images"
OUTPUT_DIR = PROJECT_DIR / "data/processed"


def build_manifest():

    print("Loading reports...")
    reports = load_reports()

    print("Indexing images...")

    image_files = list(IMAGE_DIR.rglob("*.png"))

    image_map = {
        image.stem: str(image.relative_to(PROJECT_DIR))
        for image in image_files
    }

    records = []
    missing_images = []

    for _, report in reports.iterrows():

        for image_id in report["image_ids"]:

            image_path = image_map.get(image_id)

            if image_path is None:
                missing_images.append(image_id)

            records.append({
                "report_id": report["report_id"],
                "image_id": image_id,
                "image_path": image_path,
                "findings": report["findings"],
                "impression": report["impression"],
                "indication": report["indication"]
            })

    manifest = pd.DataFrame(records)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "iu_xray_manifest.csv"
    manifest.to_csv(output_path, index=False)

    print("\n========== MANIFEST SUMMARY ==========")
    print(f"Total reports: {len(reports)}")
    print(f"Total PNG images: {len(image_files)}")
    print(f"Report-image pairs: {len(manifest)}")
    print(f"Matched images: {manifest['image_path'].notna().sum()}")
    print(f"Missing images: {len(missing_images)}")
    print(f"Reports without images: {(reports['num_images'] == 0).sum()}")

    print(f"\nSaved to: {output_path}")

    if missing_images:
        print("\nFirst missing image IDs:")
        print(missing_images[:10])

    return manifest


if __name__ == "__main__":
    build_manifest()