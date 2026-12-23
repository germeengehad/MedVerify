# MedVerify – System Methodology

## 1. Problem Definition

Radiology reports describe findings observed in medical images. Assessing the relationship between image-model evidence and report-derived textual evidence is challenging when image quality is degraded, one modality is unavailable, or the two sources appear to disagree.

MedVerify is an experimental multimodal evidence-assessment prototype for chest X-ray images and their corresponding radiology reports. It combines image-model inference, rule-based text extraction, image-quality measurements, and evidence-availability gating.

The system investigates how modality availability and image-quality criteria affect evidence selection and abstention. It does not diagnose patients, establish clinical errors, or replace radiologists. It is not a medical device.

## 2. Research Questions

The project investigates the following questions:

1. How can image and report-derived textual evidence be represented and assessed together?
2. How does image-quality-based gating affect evidence availability and abstention under controlled image degradation and missing-modality scenarios?
3. Does selecting images according to simple quality indicators reduce disagreement with report-derived labels compared with matched-coverage random selection?
4. What limitations arise when image-model scores are compared with automatically extracted labels from the corresponding reports?

These questions concern experimental evidence assessment and system behavior. They do not assume that quality-aware gating improves diagnostic performance or clinical reliability.

## 3. System Overview

MedVerify consists of four main components:

1. Image evidence extraction using a pretrained model.
2. Text evidence extraction using rule-based processing.
3. Image-quality assessment.
4. Quality-aware evidence gating with abstention.

The system represents evidence availability separately from the predicted finding label. Its gating states describe which evidence sources are available to the prototype; they do not establish whether a medical finding is clinically present or absent.

The project includes two distinct evaluation stages:

- **Initial controlled experiments:** a report-level split of 50 reports, used for prototype development, threshold estimation, missing-modality tests, and synthetic image-corruption experiments.
- **Full frontal-image evaluation:** inference on the strict frontal-image subset, followed by report-level comparison between image-model outputs and automatically extracted report labels.

The two stages answer different experimental questions and their sample sizes and thresholds must not be conflated.

## 4. Image Evidence Extraction

A pretrained DenseNet121 model from TorchXRayVision is used to obtain image-level scores.

**Model:** DenseNet121  
**Pretrained weights:** `densenet121-res224-all`

The model is used without additional training or fine-tuning.

The prototype considers eight findings:

- Edema
- Consolidation
- Effusion
- Pneumothorax
- Cardiomegaly
- Infiltration
- Pneumonia
- Atelectasis

The model produces a score for each finding. These outputs are treated as uncalibrated model scores, not calibrated probabilities of disease or clinical confidence estimates.

For report-level analysis, image scores are aggregated by report and pathology using the mean score across the contributing images. A fixed operational threshold of 0.5 is then used to derive binary image labels:

- Score >= 0.5: image-derived Present
- Score < 0.5: image-derived Absent

The 0.5 threshold is an experimental decision rule. It is not a clinically validated or calibrated probability threshold.

## 5. Text Evidence Extraction

A lightweight rule-based text-processing component extracts evidence from the Findings and Impression sections of the corresponding radiology report.

The parser identifies finding-related keywords and applies basic negation handling.

Each finding is assigned one of three states:

- **Present:** the report contains a positive statement about the finding.
- **Absent:** the report contains an explicit negative statement.
- **Not Mentioned:** the report does not provide explicit evidence about the finding.

Not Mentioned is treated as unavailable textual evidence for that finding. It is not interpreted as a negative finding.

The parser is an interpretable baseline, not a clinically validated medical NLP system. Keyword matching and simple negation rules may fail to capture uncertainty, qualified statements, temporal context, and more complex clinical language.

For the full report-level agreement analysis, only explicit Present and Absent labels are included. Not Mentioned rows are excluded from the agreement calculation.

Infiltration is also excluded from that analysis because the available report-derived labels contain no explicit Present or Absent examples for this finding.

## 6. Image Quality Assessment

Image quality is represented using three image-derived indicators:

- **Brightness:** mean grayscale pixel intensity.
- **Contrast:** standard deviation of grayscale pixel intensities.
- **Sharpness:** variance of the Laplacian.

These indicators are computational image characteristics. They are not clinically validated measures of diagnostic image quality.

Sharpness is used as the primary indicator in the experimental evidence gate. Two threshold configurations are investigated:

- **Q10:** the 10th percentile of the relevant training-set sharpness values.
- **Q25:** the 25th percentile of the relevant training-set sharpness values.

Two separate threshold sets were estimated for different experiments.

### 6.1 Image-level thresholds for corruption experiments

The initial controlled experiments used 63 training images to estimate the following image-level thresholds:

| Configuration | Image-level sharpness threshold |
|---|---:|
| Q10 | 11.4872 |
| Q25 | 25.7885 |

These thresholds were used in the held-out image-corruption experiments involving 22 test images.

### 6.2 Report-level thresholds for the main evidence-gating experiment

The main report-level gating experiment used 30 training reports. The resulting thresholds were:

| Configuration | Report-level sharpness threshold |
|---|---:|
| Q10 | 24.3832 |
| Q25 | 32.9715 |

Each report contributes eight finding-level rows in the threshold-estimation procedure. The report-level sharpness value is repeated across those findings, so each report has equal representation in the calculation.

The image-level and report-level thresholds are derived from different experimental units and must not be interchanged. Neither threshold set represents a clinically validated image-quality standard.

## 7. Baseline: Fixed-Weight Fusion

A fixed-weight numerical fusion strategy was implemented as a preliminary reference baseline.

When textual evidence is available:

`Fusion Score = 0.5 × Image Score + 0.5 × Text Evidence`

When textual evidence is unavailable, the image score is retained.

This baseline combines image-model scores and binary textual evidence despite their different scales and interpretations. Its output is therefore not treated as a calibrated prediction or a clinically meaningful probability.

In the implemented comparison, fixed-fusion binary decisions were identical to text-only decisions whenever explicit text evidence was available in the evaluated splits. Consequently, the experiment does not demonstrate a decision-level improvement over the text-only baseline.

Fixed-weight fusion is retained as a simple reference implementation, not as evidence that numerical fusion improves performance.

## 8. Quality-Aware Evidence Gating with Abstention

The main prototype uses modality availability and image quality to determine which evidence sources can be considered.

It does not directly combine image and text values into a single numerical prediction.

### 8.1 Image Evidence Gate

Image evidence is considered available to the gate when:

1. An image-derived model score is available.
2. An image-quality measurement is available.
3. The measured sharpness meets the selected training-derived threshold.

If these conditions are not met, image evidence is rejected by the gate.

### 8.2 Text Evidence Gate

Textual evidence is considered available for a finding when its extracted status is either Present or Absent.

Not Mentioned is treated as unavailable textual evidence.

### 8.3 Evidence Availability States

The system produces one of four evidence-availability states:

| State | Meaning |
|---|---|
| Both Modalities Available | Usable image evidence and explicit textual evidence are available. |
| Image Only | Usable image evidence is available, but explicit textual evidence is unavailable. |
| Text Only | Explicit textual evidence is available, but image evidence is unavailable or rejected. |
| Abstain – Insufficient Evidence | Neither modality provides usable evidence. |

These states describe the evidence available to the system. They do not establish the correctness of either modality or the clinical presence or absence of a finding.

### 8.4 Interpretation of the Gate

Q10 and Q25 represent alternative experimental sharpness cutoffs. Q25 applies a stricter threshold than Q10.

The gate is evaluated as an evidence-selection and abstention mechanism. Its behavior should not be interpreted as proof that rejected images are clinically unusable or that accepted images are diagnostically reliable.

## 9. Experimental Design and Evaluation

### 9.1 Initial Controlled Sample

The initial prototype experiments used a report-level split to avoid placing images from the same report in different splits.

| Split | Reports | Images |
|---|---:|---:|
| Training | 30 | 63 |
| Validation | 10 | 21 |
| Test | 10 | 22 |
| Total | 50 | 106 |

This sample was used for threshold estimation, preliminary baseline comparisons, missing-modality experiments, and controlled image-corruption experiments.

The held-out test set contains 10 reports. Finding-level observations are nested within reports and must not be treated as independent report-level observations.

### 9.2 Missing-Modality Evaluation

The prototype was examined under four input scenarios:

1. Complete image and text inputs.
2. Missing image.
3. Missing text.
4. Both modalities missing.

The experiment examines whether the evidence gate changes its availability state when one or both modalities are unavailable.

The missing-modality analysis is exploratory and uses a small sample of 10 reports per scenario. It describes system behavior under the tested conditions and does not establish general robustness.

### 9.3 Image Blur Evaluation

Gaussian blur was applied at multiple severity levels:

- Mild
- Moderate
- Severe

The held-out corruption experiment used 22 test images and image-level thresholds estimated from the training images.

The experiment measures changes in sharpness and the resulting image rejection behavior. Synthetic blur is a controlled perturbation and does not represent every form of real-world image degradation.

### 9.4 Noise and Contrast Corruption

Additional experiments investigated:

- Gaussian noise at multiple severity levels.
- Contrast reduction at multiple levels.

These experiments examine limitations of sharpness-based image-quality assessment.

Gaussian noise can increase Laplacian variance, causing a sharpness-only gate to accept noise-corrupted images. Adding contrast does not fully resolve this limitation.

An experimental high-frequency noise indicator was also calculated as the mean absolute residual between the image and its 3×3 median-filtered version. Although this indicator rejected the tested Gaussian-noise scenarios, it also rejected uncorrupted control images: 5 of 22 at Q10 and 13 of 22 at Q25.

The noise indicator was therefore not integrated into the primary gate. It is an experimental residual measure, not a validated medical image-noise estimator.

### 9.5 Multi-Metric Quality Comparison

Three experimental strategies were compared:

1. Sharpness only.
2. Sharpness + Contrast.
3. Sharpness + Contrast + Noise Indicator.

Sharpness plus contrast improved rejection under some tested contrast-reduction conditions. However, the additional noise indicator also rejected uncorrupted control images.

The primary prototype therefore retains sharpness-only gating, while the multi-metric results are reported as comparative experiments rather than evidence of a validated quality-assessment method.

### 9.6 Full Frontal-Image Evaluation

A separate full inference run was performed on the strict frontal-image subset.

The view audit identified 3,818 frontal images associated with 3,690 reports. Images classified as lateral or otherwise outside the strict frontal subset were not included in this inference run.

The full run processed:

| Measure | Result |
|---|---:|
| Frontal images processed | 3,818 |
| Reports represented | 3,690 |
| Failed image inferences | 0 |
| Image-pathology prediction rows | 30,544 |

The report-level agreement analysis aggregates image predictions by report and pathology. It includes only explicit Present and Absent report-derived labels.

| Measure | Result |
|---|---:|
| Explicitly labelled report-pathology rows | 7,455 |
| Unique reports in labelled analysis | 3,014 |
| Agreement | 82.68% |
| Disagreement | 17.32% |

The analysis includes seven findings with explicit report-derived labels. Infiltration is excluded because it has no explicit labels in the evaluated reports.

The agreement result measures correspondence between binary DenseNet-derived image labels and automatically extracted labels from the corresponding reports. The report-derived labels are not independent expert annotations or an external clinical reference standard. Therefore, this result must not be interpreted as diagnostic accuracy, clinical validity, or the rate of confirmed radiology-report errors.

### 9.7 Report-Clustered Bootstrap

Uncertainty intervals for report-level agreement were estimated using 2,000 bootstrap resamples, with `report_id` as the resampling unit.

The overall agreement estimate was 82.68%, with a 95% percentile bootstrap interval of 81.74%–83.57%.

The bootstrap was performed at the report level to account for the grouping of finding-level observations within reports. These intervals quantify uncertainty in agreement with the available report-derived labels; they do not quantify clinical diagnostic accuracy.

### 9.8 Quality and Agreement Association

The association between image-quality indicators and report-level agreement was examined using Spearman rank correlation.

The observed correlations were:

| Quality indicator | Spearman correlation (rho) | p-value |
|---|---:|---:|
| Sharpness | -0.0126 | 0.278 |
| Contrast | 0.0130 | 0.260 |
| Brightness | 0.0151 | 0.193 |

The observed associations were weak and did not provide evidence of a statistically significant monotonic relationship in this dataset.

This result does not establish that image quality is irrelevant. It indicates that the tested simple indicators did not show a clear monotonic association with agreement in this analysis.

### 9.9 Matched-Coverage Comparison with Random Selection

Quality-based selection strategies were compared with random selection at matched coverage levels. The purpose was to examine whether retaining reports according to a quality indicator was associated with a lower disagreement rate than retaining a random subset of similar size.

The comparison included sharpness, contrast, and brightness. Random-selection results were summarized across repeated random-selection runs using empirical 2.5th and 97.5th percentiles.

Sharpness-based selection did not demonstrate a consistent advantage over matched-coverage random selection. Contrast and brightness showed small reductions in disagreement at some coverage levels, but the observed results fell within the empirical random-selection ranges. These comparisons therefore do not provide persuasive evidence of a stable quality-based selection advantage.

The empirical random-selection ranges are descriptive permutation ranges, not inferential confidence intervals.

### 9.10 Computational Measurements

A lightweight latency benchmark measured two processing stages over 100 runs:

| Stage | Median latency | Interquartile range |
|---|---:|---:|
| Text parsing | 0.068 ms | 0.001 ms |
| Image-quality assessment | 6.721 ms | 0.669 ms |

These measurements do not include DenseNet121 inference. They must not be interpreted as end-to-end system latency.

The full frontal-image inference run was executed on CPU because CUDA was unavailable at runtime. Its recorded duration was approximately 298.88 minutes for 3,818 images. Runtime depends on hardware and execution environment.

## 10. Main Findings and Interpretation

The experiments demonstrate that:

1. A working pretrained image-inference pipeline and a rule-based text-evidence pipeline were implemented.
2. The prototype represents evidence availability using explicit modality states and an abstention state.
3. Controlled image corruption can affect sharpness measurements and image-gating behavior.
4. Sharpness alone does not reliably identify every tested corruption type, particularly Gaussian noise.
5. The full frontal-image evaluation produced 82.68% agreement with automatically extracted report-derived labels across 7,455 explicitly labelled report-pathology rows.
6. The quality indicators examined did not show a clear monotonic association with report-level agreement.
7. Sharpness-based selection did not demonstrate a consistent advantage over matched-coverage random selection.
8. Fixed-fusion decisions were identical to text-only decisions where explicit text evidence was available in the evaluated splits.

The project's contribution is the design, implementation, and experimental examination of a multimodal evidence-availability representation, simple image-quality-based gating, and abstention behavior. The results do not establish that this design improves diagnostic accuracy, clinical reliability, or decision quality over unimodal alternatives.

## 11. Limitations

The project has several important limitations:

- The initial controlled experiments use a small sample of 50 reports, with only 10 reports in the held-out test split.
- The full frontal-image evaluation uses report-derived labels that are not independent expert annotations.
- The report parser relies on keyword matching and basic negation handling, and may misinterpret qualified or complex clinical statements.
- DenseNet121 scores are uncalibrated model outputs.
- The fixed 0.5 image-score threshold is operational rather than clinically validated.
- Infiltration cannot be evaluated in the report-level agreement analysis because explicit report-derived labels are unavailable.
- Multiple images and findings may be associated with the same report; observations are therefore not all independent.
- Simple brightness, contrast, and sharpness indicators do not capture every dimension of medical image quality.
- Synthetic corruption does not fully represent real-world image degradation.
- The missing-modality experiment uses only 10 reports per scenario.
- The noise indicator is an experimental high-frequency residual proxy, not a validated medical noise estimator.
- The tested quality-based selection strategies did not demonstrate a consistent advantage over matched-coverage random selection.
- No independent clinical reference standard, radiologist adjudication, or prospective clinical validation was available.
- Computational measurements depend on the hardware and runtime environment.

Accordingly, the reported agreement and bootstrap intervals must not be interpreted as diagnostic accuracy or clinical performance estimates. The prototype is intended for research and educational evaluation only.

## 12. Intended System Output

The prototype reports an evidence-availability state for each finding.

- When both modalities provide usable evidence, both evidence sources can be inspected.
- When only one modality provides usable evidence, the system identifies the available source.
- When neither modality provides usable evidence, the system abstains.

A potential-disagreement indicator represents a discrepancy between image-model-derived and report-derived evidence. It is not a confirmed clinical error and must not be used as a diagnosis.

All outputs are experimental and require human review.

## Live Demo

**Public application:** https://medverify-demo.streamlit.app/

The hosted application is provided through Streamlit Community Cloud.
It is intended for academic demonstration and research evaluation only.
It is not a clinical diagnostic service. Use synthetic or appropriately
de-identified inputs only; do not upload patient-identifiable information.
