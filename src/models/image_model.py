import sys
import torch
import torchxrayvision as xrv

class ChestXRayModel:

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("Loading pretrained DenseNet121...")

        self.model = xrv.models.DenseNet(
            weights="densenet121-res224-all"
        )

        self.model = self.model.to(self.device)
        self.model.eval()

        self.transform = [
            xrv.datasets.XRayCenterCrop(),
            xrv.datasets.XRayResizer(224)
        ]

        print(f"Model loaded on: {self.device}")

    def predict(self, image_path):

        image = xrv.utils.load_image(image_path)

        for transform in self.transform:
            image = transform(image)

        image = torch.from_numpy(image).float().to(self.device)

        with torch.inference_mode():
            predictions = self.model(image)

        results = {
            name: float(score)
            for name, score in zip(
                self.model.pathologies,
                predictions[0].cpu().numpy()
            )
        }

        return sorted(
            results.items(),
            key=lambda item: item[1],
            reverse=True
        )


if __name__ == "__main__":

    model = ChestXRayModel()

    if len(sys.argv) > 1:
        results = model.predict(sys.argv[1])

        print("\nTop predicted findings:")
        for name, score in results[:10]:
            print(f"{name}: {score:.4f}")
    else:
        print("\nModel is ready. No image provided yet.")
