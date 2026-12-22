from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchxrayvision as xrv

PROJECT_DIR = Path(__file__).resolve().parents[2]

MANIFEST = PROJECT_DIR / "data/processed/iu_xray_manifest.csv"
OUTPUT = PROJECT_DIR / "results/blur_model_test.csv"

LIMIT = 10


def load_model():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = xrv.models.DenseNet(
        weights="densenet121-res224-all"
    ).to(device)

    model.eval()

    return model, device


def preprocess(image):

    image = xrv.datasets.XRayCenterCrop()(image)
    image = xrv.datasets.XRayResizer(224)(image)

    return torch.from_numpy(image).float()


def predict(model, device, image):

    tensor = preprocess(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        output = model(tensor)

    return output[0].cpu().numpy()


def main():

    df = pd.read_csv(MANIFEST)

    image_df = (
        df[["image_id", "image_path"]]
        .drop_duplicates()
        .head(LIMIT)
    )

    model, device = load_model()

    results = []

    print("Running on:", device)

    for _, row in image_df.iterrows():

        image_path = PROJECT_DIR / row["image_path"]

        original = xrv.utils.load_image(str(image_path))

        blurred = cv2.GaussianBlur(
            original[0],
            (15, 15),
            5
        )[None, :, :]

        original_scores = predict(
            model, device, original
        )

        blurred_scores = predict(
            model, device, blurred
        )

        difference = np.abs(
            original_scores - blurred_scores
        )

        results.append({
            "image_id": row["image_id"],
            "mean_absolute_change": float(difference.mean()),
            "max_absolute_change": float(difference.max()),
            "correlation": float(
                np.corrcoef(original_scores, blurred_scores)[0, 1]
            )
        })

        print(
            f"Processed {row['image_id']}: "
            f"MAE={difference.mean():.4f}"
        )

    result_df = pd.DataFrame(results)

    result_df.to_csv(OUTPUT, index=False)

    print("\n========== BLUR MODEL RESULTS ==========")

    print(result_df.describe().round(4))

    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    main()
