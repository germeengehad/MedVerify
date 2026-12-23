# MedVerify – System Card

**Version:** Academic Research Prototype  
**Course:** YZM5110 – Multimodal Learning  
**System:** Quality-Aware Multimodal Evidence Assessment for Chest X-ray Reports

## 1. Intended Use

MedVerify is an academic research prototype designed to assess the
availability, quality, and consistency of evidence from chest X-ray images
and associated radiology report text.

Its intended users are researchers and developers evaluating multimodal
medical AI systems.

### Out of Scope

MedVerify is not:
- A clinical diagnostic system or certified medical device.
- A replacement for radiologists or other healthcare professionals.
- An autonomous system for treatment or patient-management decisions.
- Intended for direct patient use.

## 2. Modalities and Processing

### Image Modality
- Pretrained TorchXRayVision DenseNet121.
- Weights: densenet121-res224-all.
- Produces raw image-model scores for supported findings.
- Scores are not calibrated probabilities.

### Text Modality
- Rule-based extraction from radiology report text.
- Supported outputs: Present, Absent, Not Mentioned.
- Not Mentioned means unavailable textual evidence, not a negative finding.
- The parser is not a validated clinical NLP system.

### Image Quality
- Brightness: mean grayscale intensity.
- Contrast: grayscale standard deviation.
- Sharpness: variance of the Laplacian.
- Quality-aware image acceptance uses Q10 and Q25 thresholds derived
  from training data.

## 3. Evidence Comparison and Safe Handover

The prototype compares image and text evidence only when both modalities
provide usable evidence.

- ACT: evidence summary when the available modalities agree.
- GATHER: request missing, invalid, or better-quality evidence.
- HAND OVER: flag potential cross-modal disagreement for human review.

The image-score threshold of 0.5 is an operational comparison threshold,
not a calibrated probability or clinical decision threshold.

These routing rules are experimental and have not been clinically validated.

## 4. Evaluation Summary

The research evaluation used the IU X-Ray / Open-i dataset.

- Full frontal-image inference: 3,818 images.
- Report-level comparison: 7,455 labelled report-pathology rows.
- Comparison covered seven pathologies with explicit report labels.
- Overall image-report agreement: 82.68%.
- Report-clustered bootstrap 95% confidence interval: 81.74%–83.57%.

**Interpretation limitation:** Report-derived labels are not independent
expert reference standards. Agreement must not be interpreted as diagnostic
accuracy or clinical correctness.

## 5. Calibration and Subgroup Evaluation

- Image-model outputs are raw and uncalibrated.
- Expected Calibration Error (ECE) has not been established.
- Subgroup calibration and fairness have not been established.
- External-site and prospective clinical validation have not been performed.
- Performance under distribution shift remains uncertain.

## 6. Known Failure Boundaries

| Failure condition | Potential effect | Prototype response |
|---|---|---|
| Missing image | No visual evidence | GATHER |
| Missing report finding | No explicit text evidence | GATHER |
| Blurred or low-sharpness image | Unreliable visual input | Reject image and GATHER |
| Cross-modal disagreement | Conflicting evidence | HAND OVER |
| Negation or complex report wording | Text extraction error | Human review required |
| Distribution shift | Uncertain model behavior | Not established; external validation required |

## 7. Privacy and Data Provenance

The research experiments use the IU X-Ray / Open-i dataset.

Raw medical images and detailed per-report outputs are excluded from the
public repository.

The prototype processes uploaded files locally and uses temporary storage
during analysis. This does not constitute a complete privacy or security
certification.

Before any real-world deployment, data access controls, de-identification,
retention policies, consent requirements, and institutional approvals
must be reviewed.

No C2PA provenance verification is currently implemented.

## 8. Fallback and Escalation

- Missing or degraded evidence: request better or additional input.
- Potential disagreement: hand over for human review.
- No usable evidence: abstain and request new evidence.

During academic evaluation, the responsible research operator or
supervising researcher owns escalation.

No automated clinical action is authorized.

## 9. Deployment and Monitoring

Current deployment is a reproducible local Streamlit research interface.

It is not a cloud production service or clinically authorized deployment.

Future monitoring should include:
- Input quality and modality availability.
- Abstention and routing frequencies.
- Model and parser failures.
- Latency and resource consumption.
- Human overrides and escalation outcomes.
- Subgroup performance and distribution drift.

Automated production monitoring, rollback, and clinical escalation
infrastructure are not currently established.

## 10. Overall Limitations

MedVerify demonstrates a quality-aware multimodal evidence-assessment
workflow with explicit abstention and human handover.

Its outputs are research signals, not medical conclusions. Independent
clinical validation, calibrated confidence estimation, robust clinical
NLP, privacy review, and external validation are required before any
clinical use.

## Live Demo

**Public application:** https://medverify-demo.streamlit.app/

The hosted application is provided through Streamlit Community Cloud.
It is intended for academic demonstration and research evaluation only.
It is not a clinical diagnostic service. Use synthetic or appropriately
de-identified inputs only; do not upload patient-identifiable information.
