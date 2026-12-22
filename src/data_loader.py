from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_DIR / "data/raw/iu_xray/reports/ecgen-radiology"


def get_abstract_text(root, label):
    """Extract AbstractText using its Label attribute."""
    for element in root.iter("AbstractText"):
        if element.attrib.get("Label", "").upper() == label.upper():
            return "".join(element.itertext()).strip()

    return ""


def load_reports():
    records = []

    xml_files = sorted(REPORTS_DIR.glob("*.xml"))

    for xml_file in xml_files:
        try:
            root = ET.parse(xml_file).getroot()

            findings = get_abstract_text(root, "FINDINGS")
            impression = get_abstract_text(root, "IMPRESSION")
            indication = get_abstract_text(root, "INDICATION")
            comparison = get_abstract_text(root, "COMPARISON")

            image_ids = []

            for url in root.iter("url"):
                if url.text:
                    image_name = Path(url.text.strip()).name
                    image_ids.append(Path(image_name).stem)

            records.append({
                "report_id": xml_file.stem,
                "indication": indication,
                "comparison": comparison,
                "findings": findings,
                "impression": impression,
                "image_ids": image_ids,
                "num_images": len(image_ids)
            })

        except ET.ParseError:
            print(f"Could not parse: {xml_file}")

    return pd.DataFrame(records)


if __name__ == "__main__":
    df = load_reports()

    print("\nDataset Summary")
    print("----------------------")
    print(f"Total reports: {len(df)}")
    print(f"Reports with findings: {(df['findings'] != '').sum()}")
    print(f"Reports with impression: {(df['impression'] != '').sum()}")
    print(f"Reports with images: {(df['num_images'] > 0).sum()}")

    print("\nSample report:")
    print(df.head(1).to_string(index=False))
