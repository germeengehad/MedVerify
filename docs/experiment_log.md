# MedVerify – Experiment Log

**Project:** Quality-Aware Multimodal Medical Evidence Verification  
**Dataset:** IU X-Ray  
**Image Model:** Pretrained DenseNet121 (TorchXRayVision)  
**Date:** 13 December 2026

---

## Experiment 1: Baseline Image and Text Analysis

**Script:** `src/evaluation/run_baseline.py`

### Objective
Establish initial image-model predictions and text-derived evidence for paired chest X-ray images and radiology reports.

### Configuration
- Dataset: IU X-Ray
- Reports sampled: 50
- Random seed: 42
- Images evaluated: 106
- Prediction rows: 848
- Image model: Pretrained DenseNet121
- Text processing: Rule-based keyword and negation detection

### Outputs
- `results/baseline_predictions.csv`
- `results/report_level_baseline.csv`

### Observations
- The text parser identified findings as Present, Absent, or Not Mentioned.
- Most pathology entries were Not Mentioned.
- Image-model scores varied across pathologies and images.
- The image scores should not be interpreted as calibrated clinical probabilities.

### Limitations
- The text parser uses regular expressions and does not understand complex medical language.
- The dataset does not provide direct ground-truth labels for image-report consistency.

---

## Experiment 2: Image Quality Assessment

**Script:** `src/evaluation/image_quality.py`

### Objective
Measure basic technical image-quality characteristics across the IU X-Ray image collection.

### Configuration
- Unique images analyzed: 7,470
- Image dimensions: 512 pixels wide, with variable height
- Metrics:
  - Brightness: Mean grayscale intensity
  - Contrast: Standard deviation of grayscale intensity
  - Sharpness: Variance of the Laplacian

### Results

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| Brightness | 122.906 | 24.186 |
| Contrast | 60.432 | 15.961 |
| Sharpness | 78.511 | 85.542 |

### Output
`results/image_quality.csv`

### Interpretation
The dataset contains substantial variation in image-quality measurements, particularly sharpness.

These metrics are technical proxies and are not clinically validated measures of radiographic quality.

---

## Experiment 3: Model Sensitivity to Image Blur

**Script:** `src/evaluation/blur_model_test.py`

### Objective
Investigate whether image degradation affects the predictions of the pretrained DenseNet121 model.

### Configuration
- Images tested: 10
- Corruption: Gaussian blur
- Kernel size: 15 × 15
- Sigma: 5
- Comparison: Original versus blurred image predictions

### Results

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| Mean Absolute Change | 0.0956 | 0.0470 |
| Maximum Absolute Change | 0.3127 | 0.1104 |
| Prediction Correlation | 0.7858 | 0.1898 |

### Interpretation
The experiment indicates that image blur can substantially change the model's output scores.

This supports investigating image-quality-aware processing.

### Limitation
The experiment used only 10 images and does not establish diagnostic accuracy or clinical reliability.

---

## Experiment 4: Blur Severity Analysis

**Script:** `src/evaluation/blur_severity_test.py`

### Objective
Evaluate how different levels of image blur affect DenseNet121 predictions.

### Configuration
- Images tested: 100
- Random seed: 42
- Corruption: Gaussian blur
- Mild: Kernel 5 × 5, sigma 1.5
- Moderate: Kernel 9 × 9, sigma 3
- Severe: Kernel 15 × 15, sigma 5

### Results

| Blur Level | MAE Mean | MAE Std | Max Change Mean | Correlation Mean |
|---|---:|---:|---:|---:|
| Mild | 0.0416 | 0.0220 | 0.2219 | 0.9063 |
| Moderate | 0.0658 | 0.0299 | 0.2968 | 0.8371 |
| Severe | 0.0880 | 0.0402 | 0.3267 | 0.7894 |

### Interpretation
As blur severity increases:
- Mean absolute prediction change increases.
- Prediction correlation decreases.
- The model's output becomes less stable relative to the original image.

This provides experimental motivation for incorporating image-quality information into the multimodal fusion strategy.

### Output
`results/blur_severity_test.csv`

---

## Experiment 5: Image Quality Under Different Blur Levels

**Script:** `src/evaluation/blur_quality_analysis.py`

### Objective
Verify that the applied Gaussian blur levels produce measurable changes in image sharpness.

### Configuration
- Images tested: 100
- Random seed: 42
- Sharpness metric: Variance of the Laplacian
- Conditions: Original, mild, moderate, and severe blur

### Results

| Blur Level | Mean Sharpness | Standard Deviation | Median | Reduction (%) |
|---|---:|---:|---:|---:|
| Original | 68.9548 | 67.0548 | 46.5631 | 0.00 |
| Mild | 4.1176 | 2.3908 | 3.3873 | 94.0285 |
| Moderate | 1.9307 | 0.4936 | 1.7884 | 97.2001 |
| Severe | 1.5514 | 0.1934 | 1.5567 | 97.7501 |

### Interpretation
The sharpness metric decreases substantially as blur severity increases.

Together with Experiment 4, these results show:
1. Gaussian blur produces measurable image degradation.
2. DenseNet121 predictions change as image quality deteriorates.
3. Image-quality indicators may be useful when deciding how much to rely on image evidence.

### Output
`results/blur_quality_analysis.csv`

---

## Overall Findings So Far

The completed experiments establish:

1. A working pretrained image-model baseline.
2. A preliminary rule-based text-evidence baseline.
3. A paired IU X-Ray image-report data pipeline.
4. Technical image-quality measurements.
5. Empirical evidence that image blur affects model prediction stability.

### Current Research Direction

Investigate whether quality-aware multimodal fusion and an uncertainty/abstention mechanism can behave more reliably than fixed fusion when:
- Image quality deteriorates.
- One modality is unavailable.
- Text evidence is insufficient.
- Image and text evidence appear to disagree.

### Important Scientific Qualifications

- DenseNet121 scores are not calibrated clinical probabilities.
- Regex-derived text labels are weak baseline evidence.
- IU X-Ray matched pairs do not provide ground-truth clinical consistency labels.
- Synthetic mismatches must be reported as synthetic, not as confirmed medical errors.
- Prediction stability is not equivalent to diagnostic accuracy.
- No clinical validation has been performed.

### Project Completion Status

The following experiments have been implemented and documented:

1. Baseline image and text evidence extraction.
2. Image-quality assessment using brightness, contrast, and sharpness.
3. Fixed-weight fusion baseline.
4. Quality-aware evidence gating with Q10 and Q25 configurations.
5. Missing-image, missing-text, and both-missing scenarios.
6. Held-out synthetic image-blur evaluation.
7. Gaussian-noise and contrast-corruption evaluation.
8. Multi-metric image-quality comparison.

### Remaining Finalization Tasks

1. Complete the README and reproducibility instructions.
2. Verify dependency installation and environment documentation.
3. Review files intended for version control and exclude raw medical data and model weights.
4. Run final consistency checks on saved results and documentation.
5. Prepare the final report and project demonstration.

No additional experimental features are planned for the frozen submission version.

## Multi-Metric Image Quality Assessment

Date: 13 December 2026

Objective:
Evaluate whether combining sharpness, contrast, and a high-frequency
noise indicator improves image-quality gating under synthetic corruption.

Experimental setup:
- Training set: 30 reports, 63 images.
- Held-out test set: 10 reports, 22 images.
- Thresholds estimated using training images only.
- Corruptions: Gaussian noise and contrast reduction.
- Noise indicator: mean absolute residual between the original image
  and its 3x3 median-filtered version.

Training thresholds:
- Q10 sharpness: 11.4872
- Q10 contrast: 29.9033
- Q10 noise indicator: 0.8739
- Q25 sharpness: 25.7885
- Q25 contrast: 35.5577
- Q25 noise indicator: 0.6922

Main findings:

1. Sharpness-only gating accepted all Gaussian-noise-corrupted
   test images, showing that Laplacian variance alone is insufficient
   for detecting this type of high-frequency corruption.

2. Adding contrast did not solve the Gaussian-noise limitation.

3. Adding the experimental noise indicator rejected all Gaussian-noise
   scenarios, but also rejected 5/22 uncorrupted control images at Q10
   and 13/22 at Q25.

4. Sharpness + Contrast improved rejection of moderate contrast
   reduction compared with sharpness alone.

5. The noise indicator was not integrated into the main gating method
   because of its rejection of uncorrupted control images.

Limitations:
- Only 22 held-out images were evaluated.
- Corruptions were synthetic.
- The uncorrupted images are experimental controls, not independently
  verified clinically acceptable images.
- The noise indicator is a high-frequency residual proxy, not a
  validated medical image-noise estimator.
- No clinical image-quality ground truth was available.

Decision:
Retain sharpness-only gating as the primary experimental method.
Keep multi-metric results as a comparative robustness experiment.
Do not claim clinical image-quality validation.

## 22 December 2026 — Reproducible Report-Level Agreement Analysis

### Objective
Make the full-frontal report-level image/text agreement analysis reproducible from its source prediction and image-quality files.

### Inputs
- `results/full_frontal_baseline_predictions.csv`
- `results/image_quality.csv`

### Procedure
1. Join image predictions with image-quality measurements using `image_id` (many-to-one validation).
2. Aggregate image-level records by `report_id` and `pathology`.
3. Calculate the mean image score and mean brightness, contrast, and sharpness for each report-pathology group.
4. Record the number of unique images contributing to each group.
5. Exclude text findings labelled `Not Mentioned`.
6. Encode `Present` as 1 and `Absent` as 0.
7. Convert image scores to binary labels using a fixed threshold of 0.5.
8. Calculate agreement and disagreement between image-derived labels and report-derived text labels.

### Data-integrity checks
- 29,520 report-pathology groups were aggregated.
- No report-pathology group contained conflicting text-status values.
- The script validates this condition and stops if conflicting values are found.
- The rebuilt CSV was compared against the previously generated analysis table using exact DataFrame equality; all rows and columns matched.

### Results
- Explicitly labelled report-pathology rows: 7,455.
- Unique reports represented in the labelled analysis: 3,014.
- Agreement: 0.826828 (82.68%).
- Disagreement: 0.173172 (17.32%).

### Reproducibility artifact
`src/evaluation/build_report_level_agreement.py`

### Interpretation and limitations
These values represent agreement between DenseNet-derived binary image labels and labels extracted automatically from the corresponding radiology reports. The report-derived labels are not independent expert annotations or an external clinical reference standard. Therefore, agreement must not be interpreted as diagnostic accuracy or clinical validity. DenseNet scores are uncalibrated model scores, and the 0.5 threshold is an operational decision threshold rather than a calibrated probability cutoff.

## Live Demo

**Public application:** https://medverify-demo.streamlit.app/

The hosted application is provided through Streamlit Community Cloud.
It is intended for academic demonstration and research evaluation only.
It is not a clinical diagnostic service. Use synthetic or appropriately
de-identified inputs only; do not upload patient-identifiable information.
