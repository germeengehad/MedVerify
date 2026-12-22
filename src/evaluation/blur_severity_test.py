from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchxrayvision as xrv
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parents[2]

MANIFEST = PROJECT_DIR / "data/processed/iu_xray_manifest.csv"
OUTPUT = PROJECT_DIR / "results/blur_severity_test.csv"

LIMIT = 100
SEED = 42

BLUR_LEVELS = {
    "mild": (5, 1.5),
    "moderate": (9, 3),
    "severe": (15, 5)
}


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Loading DenseNet121...")

    model = xrv.models.DenseNet(
        weights="densenet121-res224-all"
    ).to(device)

    model.eval()

    df = pd.read_csv(MANIFEST)

    image_df = (
        df[["image_id", "image_path"]]
        .drop_duplicates()
        .sample(n=min(LIMIT, df["image_id"].nunique()),
                random_state=SEED)
    )

    results = []

    for _, row in tqdm(
        image_df.iterrows(),
        total=len(image_df),
        desc="Testing blur levels"
    ):

        path = PROJECT_DIR / row["image_path"]

        original = xrv.utils.load_image(str(path))

        with torch.inference_mode():

            original_tensor = torch.from_numpy(
                xrv.datasets.XRayResizer(224)(
                    xrv.datasets.XRayCenterCrop()(original)
                )
            ).float().unsqueeze(0).to(device)

            original_scores = model(
                original_tensor
            )[0].cpu().numpy()

        for level, (kernel, sigma) in BLUR_LEVELS.items():

            blurred = cv2.GaussianBlur(
                original[0],
                (kernel, kernel),
                sigma
            )[None, :, :]

            transformed = xrv.datasets.XRayResizer(224)(
                xrv.datasets.XRayCenterCrop()(blurred)
            )

            tensor = torch.from_numpy(
                transformed
            ).float().unsqueeze(0).to(device)

            with torch.inference_mode():
                scores = model(tensor)[0].cpu().numpy()

            results.append({
                "image_id": row["image_id"],
                "blur_level": level,
                "mae": float(
                    np.abs(original_scores - scores).mean()
                ),
                "max_change": float(
                    np.abs(original_scores - scores).max()
                ),
                "correlation": float(
                    np.corrcoef(original_scores, scores)[0, 1]
                )
            })

    result_df = pd.DataFrame(results)

    result_df.to_csv(OUTPUT, index=False)

    print("\n========== BLUR SEVERITY RESULTS ==========")

    print(
        result_df.groupby("blur_level")[
            ["mae", "max_change", "correlation"]
        ].agg(["mean", "std"]).round(4)
    )

    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    main()
