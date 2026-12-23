# MedVerify – Failure Analysis

**Course:** YZM5110 – Multimodal Learning  
**System:** Quality-Aware Multimodal Evidence Assessment for Chest X-ray Reports

## 1. Purpose

This document records observed and anticipated failure conditions in
MedVerify. It follows the Week 11 reliability framework:

- Trigger
- Observable Failure
- Broken Interface
- Severity / Blast Radius
- Preventive Control
- Verification Status

The system is an academic research prototype, not a clinical diagnostic tool.

## 2. Tested Failure Scenarios

| Scenario | Trigger | Observable Failure / Risk | Broken Interface | Preventive Control | Verification |
|---|---|---|---|---|---|
| Missing image | No image is supplied | Visual evidence is unavailable | Image input | GATHER; do not infer image findings | Tested |
| Missing explicit text finding | Finding is Not Mentioned | Text evidence is unavailable | Text input | GATHER; do not treat Not Mentioned as Absent | Tested |
| Blurred image | Gaussian blur applied to input | Image quality becomes unreliable | Image quality assessment | Reject low-sharpness image and GATHER | Tested |
| Cross-modal conflict | Text and image indications differ | Modalities provide conflicting evidence | Cross-modal comparison | HAND OVER for human review | Tested |
| Matching evidence | Text and image indications agree | No detected disagreement for that finding | Cross-modal comparison | ACT as an evidence summary, not a diagnosis | Tested |
| Both modalities unavailable | Image and explicit text evidence are absent | No usable evidence remains | Multimodal evidence interface | Abstain and request new evidence | Tested in missing-modality evaluation |

## 3. Blur Stress Test

A controlled Gaussian-blur experiment was performed using temporary
copies of the sample image. The original image was not modified.

Original image sharpness: 41.187

Quality thresholds:
- Q10: 24.383
- Q25: 32.971

| Gaussian kernel | Measured sharpness | Q10 response | Q25 response |
|---:|---:|---|---|
| 15 × 15 | 2.072 | Reject / GATHER | Reject / GATHER |
| 31 × 31 | 1.712 | Reject / GATHER | Reject / GATHER |
| 51 × 51 | 1.621 | Reject / GATHER | Reject / GATHER |
| 71 × 71 | 1.568 | Reject / GATHER | Reject / GATHER |

**Finding:** All tested blurred images fell below both quality thresholds.
The quality gate rejected them rather than allowing unreliable visual
evidence into the comparison stage.

**Limitation:** This controlled test uses one sample image and does not
establish robustness across all image acquisition conditions.

## 4. Cross-Modal Routing Test

A synthetic report was used to exercise the comparison and routing logic:

- Cardiomegaly is present.
- No pleural effusion.
- Pulmonary edema is present.

Observed outcomes:

| Finding | Text evidence | Image score | Comparison | Route |
|---|---|---:|---|---|
| Cardiomegaly | Present | 0.6215 | Agreement | ACT |
| Effusion | Absent | 0.3943 | Agreement | ACT |
| Edema | Present | 0.2129 | Potential Disagreement | HAND OVER |

Other findings without explicit text evidence were classified as
Insufficient Evidence and routed to GATHER.

**Important:** The 0.5 image-score threshold is an operational threshold,
not a calibrated probability or clinical decision threshold. These
synthetic examples verify software behavior, not clinical correctness.

## 5. Failure Taxonomy and Remaining Risks

| Failure category | Trigger / Example | Potential impact | Preventive or mitigating control | Status |
|---|---|---|---|---|
| Missing or degraded input | Missing image or blurred image | Unreliable or incomplete evidence | Quality gate, abstention, GATHER | Partially tested |
| Cross-modal conflict | Image and report indications differ | Incorrectly treating conflicting evidence as settled | HAND OVER | Tested with synthetic example |
| Text extraction error | Complex negation, uncertain wording, or unsupported phrasing | Incorrect Present/Absent classification | Conservative interpretation and human review | Known risk; not comprehensively tested |
| Modality collapse | One modality dominates despite missing or weak evidence | Misleading multimodal output | Explicit modality availability and quality checks | Mitigated by design; further testing needed |
| Distribution shift | Different hospital, scanner, population, or acquisition protocol | Uncertain model performance | External validation and monitoring | Not evaluated |
| Model-score misinterpretation | Treating raw scores as probabilities | Overconfidence in evidence | Explicitly label scores as uncalibrated | Documented limitation |
| Data provenance uncertainty | Image origin or processing history is unknown | Uncertain data authenticity | Provenance verification in future work | C2PA not implemented |

## 6. Severity and Human Oversight

Potential severity is highest when unreliable or conflicting evidence
is presented as a definitive medical conclusion.

MedVerify mitigates this risk at the prototype level by:
- Rejecting images that fail the configured sharpness gate.
- Distinguishing missing text evidence from an explicit negative finding.
- Flagging potential cross-modal disagreement.
- Providing GATHER and HAND OVER routes.
- Avoiding autonomous clinical actions.

The responsible research operator or supervising researcher owns
escalation during academic evaluation.

These controls reduce certain software-level risks but do not establish
clinical safety.

## 7. Regression Tests and Future Work

Future regression testing should include:

1. More blur, noise, brightness, and contrast perturbations.
2. Missing-image, missing-text, and both-missing cases.
3. Complex negation and uncertainty in report language.
4. Conflicting evidence across a larger and independently labelled sample.
5. Out-of-distribution images from external institutions.
6. Calibration evaluation using an appropriate held-out reference set.
7. Runtime failures, malformed uploads, and resource exhaustion.

Each newly observed failure should be recorded with its trigger,
observable behavior, affected interface, severity, preventive control,
and regression-test result.

## 8. Overall Assessment

The current experiments demonstrate basic handling of missing evidence,
low-sharpness images, and synthetic cross-modal agreement or disagreement.

They do not establish diagnostic accuracy, clinical robustness,
calibration, fairness, or safety for real-world medical use.

MedVerify should therefore remain an academic research prototype
with human oversight and explicit limitations.

## Live Demo

**Public application:** https://medverify-demo.streamlit.app/

The hosted application is provided through Streamlit Community Cloud.
It is intended for academic demonstration and research evaluation only.
It is not a clinical diagnostic service. Use synthetic or appropriately
de-identified inputs only; do not upload patient-identifiable information.
