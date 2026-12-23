# Dataset Documentation

## 1. Dataset Overview

**Dataset:** Indiana University Chest X-ray (IU X-Ray)  
**Source:** Open-i, National Library of Medicine (NLM)  
**Data modalities:**
- Chest X-ray images.
- Radiology reports in XML format.

The IU X-Ray dataset was selected because it provides paired radiographic images and corresponding medical reports, making it suitable for investigating multimodal evidence processing.

## 2. Data Source

The dataset was obtained from the Open-i collection:

- Images: `NLMCXR_png.tgz`
- Reports: `NLMCXR_reports.tgz`

The original files were downloaded and extracted locally.

Project data directories:

```text
data/
├── raw/
│   └── iu_xray/
│       ├── images/
│       └── reports/
└── processed/
    └── iu_xray_manifest.csv
```

## 3. Dataset Statistics

### Original Dataset

| Component | Count |
|---|---:|
| XML reports | 3,955 |
| PNG images | 7,470 |
| Reports with findings | 3,425 |
| Reports with impression | 3,921 |
| Reports with image references | 3,851 |

### Manifest Construction

The script `src/build_manifest.py` was used to associate image files with their corresponding reports.

| Metric | Count |
|---|---:|
| Total reports | 3,955 |
| Total PNG images | 7,470 |
| Matched images | 7,470 |
| Missing image files | 0 |
| Reports without images | 104 |
| Unique reports represented in manifest | 3,851 |

The resulting manifest contains 7,470 image-report association rows.

A single report can be associated with multiple images.

## 4. Report-Level Data Quality

Among the 3,851 reports represented in the manifest:

| Metric | Count |
|---|---:|
| Reports with findings | 3,337 |
| Reports with impression | 3,820 |
| Reports with both findings and impression | 3,331 |
| Reports without findings | 514 |
| Reports without impression | 31 |
| Reports with two images | 3,208 |
| Reports with one image | 446 |

Some reports may contain more than two images.

Missing report sections were retained as missing values rather than automatically interpreted as negative findings.

## 5. Preprocessing

### 5.1 XML Report Parsing

The XML reports were parsed to extract:

- Report identifier.
- Findings.
- Impression.
- Indication.
- Referenced image identifiers.

The extracted information was stored in a structured CSV manifest.

### 5.2 Image Matching

Image identifiers were extracted from report image references and matched against PNG filenames.

All 7,470 available PNG images were successfully matched to report references during manifest construction.

### 5.3 Image Preprocessing

The pretrained TorchXRayVision image pipeline applies:

1. Image loading.
2. X-ray center cropping.
3. Resizing to 224 × 224 pixels.
4. Conversion to a PyTorch tensor.

The same preprocessing pipeline is used during image inference.

### 5.4 Text Preprocessing

The report text is processed using a lightweight rule-based parser.

Eight findings are currently considered:

- Edema
- Consolidation
- Effusion
- Pneumothorax
- Cardiomegaly
- Infiltration
- Pneumonia
- Atelectasis

Each finding receives one of three statuses:

- Present
- Absent
- Not Mentioned

Not Mentioned is treated as unavailable evidence, not as an absent finding.

The parser uses keyword matching and basic negation patterns. It is considered a baseline method rather than a clinically validated medical NLP system.

## 6. Experimental Subset

For the initial baseline experiments, 50 unique reports were selected using:

- Random sampling.
- Random seed: 42.
- Reports with both findings and impression available.

The selected reports contained 106 images, resulting in 848 image-pathology prediction rows.

This subset was used to develop and test the initial multimodal pipeline within the available project time.

The subset is not claimed to represent the full dataset statistically.

## 7. Train, Validation, and Test Splitting

The 50 selected reports were divided by report identifier:

| Split | Reports | Rows |
|---|---:|---:|
| Training | 30 | 240 |
| Validation | 10 | 80 |
| Test | 10 | 80 |
| Total | 50 | 400 |

The split was performed at the report level rather than the individual image-row level.

This prevents images or pathology rows belonging to the same report from appearing in multiple splits.

No report identifier overlap was observed between the three splits.

### Split Files

```text
results/
├── splits/
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
└── encoded_splits/
    ├── train.csv
    ├── validation.csv
    └── test.csv
```

## 8. Text Evidence Availability

The encoded experimental data contains the following distributions:

| Split | Not Mentioned | Absent | Present |
|---|---:|---:|---:|
| Training | 175 | 56 | 9 |
| Validation | 61 | 12 | 7 |
| Test | 60 | 18 | 2 |

The high proportion of Not Mentioned entries is an important limitation.

The system must not interpret missing textual evidence as a negative medical finding.

## 9. Full Frontal-Image Evaluation

In addition to the initial 50-report development subset, a separate full-scale inference run was conducted using the strict frontal-image subset.

### 9.1 Frontal-Image Selection

The view audit identified frontal and lateral image references. For this experiment, the strict frontal subset was defined by retaining frontal image identifiers and excluding identifiers also classified as lateral.

| Metric | Count |
|---|---:|
| Strict frontal images processed | 3,818 |
| Reports represented by these images | 3,690 |
| Failed image inferences | 0 |
| Image-pathology prediction rows | 30,544 |

The prediction output contains eight finding scores for each processed image.

This full inference run is separate from the initial 50-report train/validation/test experiment.

### 9.2 Report-Level Agreement Dataset

Image predictions were aggregated by report identifier and finding. Only explicit Present and Absent report-derived labels were retained for the agreement analysis. Not Mentioned entries were excluded rather than treated as negative labels.

| Metric | Count |
|---|---:|
| Explicitly labelled report-pathology rows | 7,455 |
| Unique reports represented in the analysis | 3,014 |
| Findings included | 7 |
| Overall agreement | 82.68% |
| Overall disagreement | 17.32% |

The seven findings with explicit report-derived labels were Atelectasis, Cardiomegaly, Consolidation, Edema, Effusion, Pneumonia, and Pneumothorax.

Infiltration was excluded because no explicit Present or Absent report-derived labels were available for it in this analysis.

The image-derived binary labels use an operational score threshold of 0.5. This threshold is not a clinically calibrated decision threshold.

### 9.3 Interpretation and Data Limitations

The agreement analysis measures correspondence between image-model-derived labels and labels automatically extracted from the corresponding reports. These report-derived labels are not independent expert annotations or an external clinical reference standard.

Therefore, the 82.68% result must not be interpreted as diagnostic accuracy, clinical validity, or the percentage of confirmed radiology-report errors.

The 3,014 reports in the agreement analysis are fewer than the 3,690 reports represented in the frontal-image inference run because the agreement calculation requires explicit report-derived labels for the findings being evaluated.

The full evaluation outputs are generated artifacts and are documented separately from the original dataset and the initial 50-report experimental splits.

## 10. Dataset Limitations

1. IU X-Ray does not provide direct ground-truth labels for whether every report statement is supported by its corresponding image.
2. The report text contains anonymization placeholders such as `XXXX`.
3. Some reports have missing Findings or Impression sections.
4. Multiple images may belong to the same report.
5. The initial experimental subset contains only 50 reports.
6. The rule-based text parser may fail to recognize complex negation, uncertainty, and contextual medical expressions.
7. The dataset and experiments do not establish clinical diagnostic validity.

## 11. Reproducibility

Important dataset preparation scripts:

```text
src/
├── data_loader.py
└── build_manifest.py
```

The processed manifest is stored at:

```text
data/processed/iu_xray_manifest.csv
```

Experimental splits are stored under:

```text
results/splits/
```

The random seed used for the initial 50-report sample is 42.

The original dataset must be downloaded separately; it is not assumed to be included in the public repository.

## Live Demo

**Public application:** https://medverify-demo.streamlit.app/

The hosted application is provided through Streamlit Community Cloud.
It is intended for academic demonstration and research evaluation only.
It is not a clinical diagnostic service. Use synthetic or appropriately
de-identified inputs only; do not upload patient-identifiable information.
