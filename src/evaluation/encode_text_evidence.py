from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_DIR / "results/splits"
OUTPUT_DIR = PROJECT_DIR / "results/encoded_splits"


STATUS_MAP = {
    "Absent": 0.0,
    "Present": 1.0,
    "Not Mentioned": None
}


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in ["train", "validation", "test"]:

        df = pd.read_csv(INPUT_DIR / f"{split}.csv")

        df["text_evidence"] = df["text_status"].map(
            STATUS_MAP
        )

        df["text_available"] = (
            df["text_evidence"].notna().astype(int)
        )

        df.to_csv(
            OUTPUT_DIR / f"{split}.csv",
            index=False
        )

        print(f"\n{split.upper()}")
        print(df["text_status"].value_counts())
        print(
            "Text available:",
            df["text_available"].sum(),
            "/",
            len(df)
        )

    print("\nEncoded splits saved successfully.")


if __name__ == "__main__":
    main()