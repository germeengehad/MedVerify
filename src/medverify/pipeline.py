from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models.image_model import ChestXRayModel
from models.text_model import analyze_report, PATHOLOGIES
from evaluation.image_quality import assess_image_quality


# Report-level thresholds calculated using training data only.
QUALITY_THRESHOLDS = {
    "Q10": 24.38316915479034,
    "Q25": 32.97145337930259,
}


class MedVerifyPipeline:
    """
    Backend for multimodal chest X-ray report evidence assessment.

    Supports image-only, text-only, multimodal, and no-evidence inputs.
    The image model is loaded only when image input is provided.
    """

    def __init__(self, image_model=None):
        self.image_model = image_model

    def _get_image_model(self):
        if self.image_model is None:
            self.image_model = ChestXRayModel()
        return self.image_model

    @staticmethod
    def _apply_gate(image_available, sharpness, text_status, threshold):
        text_available = text_status in ["Present", "Absent"]

        if not image_available:
            image_gate = "Image Missing"
            usable_image = False
        elif sharpness is None:
            image_gate = "Quality Unavailable"
            usable_image = False
        elif sharpness < threshold:
            image_gate = "Rejected - Low Sharpness"
            usable_image = False
        else:
            image_gate = "Accepted"
            usable_image = True

        if usable_image and text_available:
            evidence_status = "Both Modalities Available"
        elif usable_image and not text_available:
            evidence_status = "Image Only"
        elif not usable_image and text_available:
            evidence_status = "Text Only"
        else:
            evidence_status = "Abstain - Insufficient Evidence"

        return {
            "image_gate": image_gate,
            "evidence_status": evidence_status,
            "usable_image": usable_image,
            "text_evidence_status": (
                text_status if text_available else "Not Available"
            ),
        }

    def analyze(self, image_paths=None, report_text=""):

        # Normalize optional image input.
        if image_paths is None:
            image_paths = []
        elif isinstance(image_paths, (str, Path)):
            image_paths = [image_paths]

        image_paths = [Path(path) for path in image_paths]

        for path in image_paths:
            if not path.is_file():
                raise FileNotFoundError(f"Image not found: {path}")

        # Default values represent unavailable image evidence.
        mean_sharpness = None
        mean_brightness = None
        mean_contrast = None
        image_scores = {pathology: None for pathology in PATHOLOGIES}

        # Process images only when image input exists.
        if image_paths:
            quality_results = []
            predictions_per_image = []
            image_model = self._get_image_model()

            for path in image_paths:
                quality = assess_image_quality(path)

                if quality is None:
                    raise ValueError(f"Could not read image: {path}")

                quality_results.append(quality)

                predictions = dict(image_model.predict(str(path)))
                predictions_per_image.append(predictions)

            mean_sharpness = float(
                np.mean([item["sharpness"] for item in quality_results])
            )
            mean_brightness = float(
                np.mean([item["brightness"] for item in quality_results])
            )
            mean_contrast = float(
                np.mean([item["contrast"] for item in quality_results])
            )

            for pathology in PATHOLOGIES:
                scores = [
                    predictions[pathology]
                    for predictions in predictions_per_image
                    if pathology in predictions
                ]

                image_scores[pathology] = (
                    float(np.mean(scores)) if scores else None
                )

        # Analyze text even when no image is provided.
        text_results = analyze_report(report_text or "")

        findings = []

        for pathology in PATHOLOGIES:
            image_score = image_scores[pathology]
            text_status = text_results[pathology]
            text_available = text_status in ["Present", "Absent"]
            threshold_results = {}

            for threshold_name, threshold_value in QUALITY_THRESHOLDS.items():
                gate = self._apply_gate(
                    image_available=image_score is not None,
                    sharpness=mean_sharpness,
                    text_status=text_status,
                    threshold=threshold_value,
                )

                gate["usable_image_score"] = (
                    image_score if gate["usable_image"] else None
                )

                # Compare modalities only when both provide usable evidence.
                if not gate["usable_image"] or image_score is None:
                    comparison = "Insufficient Evidence"
                    routing = "GATHER"
                    routing_reason = "Image evidence is missing or failed the quality gate."
                elif not text_available:
                    comparison = "Insufficient Evidence"
                    routing = "GATHER"
                    routing_reason = "No explicit Present/Absent report evidence is available."
                else:
                    # 0.5 is an operational comparison threshold, not a calibrated probability.
                    image_indication = "Present" if image_score >= 0.5 else "Absent"

                    if image_indication == text_status:
                        comparison = "Agreement"
                        routing = "ACT"
                        routing_reason = "Both modalities provide matching evidence."
                    else:
                        comparison = "Potential Disagreement"
                        routing = "HAND OVER"
                        routing_reason = "Image and report evidence differ; human review is required."

                gate["comparison"] = comparison
                gate["routing"] = routing
                gate["routing_reason"] = routing_reason

                threshold_results[threshold_name] = gate

            findings.append({
                "finding": pathology,
                "image_score": image_score,
                "text_status": text_status,
                "threshold_results": threshold_results,
            })

        return {
            "number_of_images": len(image_paths),
            "image_quality": {
                "mean_brightness": mean_brightness,
                "mean_contrast": mean_contrast,
                "mean_sharpness": mean_sharpness,
            },
            "thresholds": QUALITY_THRESHOLDS.copy(),
            "findings": findings,
            "disclaimer": (
                "Research prototype only. Not intended for clinical "
                "diagnosis or independent medical decision-making."
            ),
        }
