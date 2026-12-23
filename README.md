# MedVerify
### Quality-Aware Multimodal Evidence Assessment for Chest X-ray Reports

MedVerify is an academic research prototype for exploring evidence assessment using chest X-ray images and radiology report text. It combines pretrained image-model scores, rule-based text extraction, image-quality measurements, and an evidence-gating mechanism with abstention.

> **Disclaimer:** This is a research prototype, not a medical device. It must not be used for clinical diagnosis, treatment, or patient-care decisions.

## 1. Project Overview

MedVerify uses two modalities:

- **Image:** Pretrained DenseNet121 from TorchXRayVision.
- **Text:** Rule-based extraction of findings from radiology report text (Findings and Impression).

Image quality is described using brightness, contrast, and Laplacian-variance sharpness.

### Evidence states

| State | Meaning |
|---|---|
| Both Modalities Available | Image and text evidence are available. |
| Image Only | Image evidence is accepted; explicit text evidence is unavailable. |
| Text Only | Image evidence is rejected; explicit text evidence is available. |
| Abstain – Insufficient Evidence | Available evidence is insufficient under the selected gate. |

These states describe evidence availability and system behavior; they do not indicate clinical reliability.

### Cross-modal evidence comparison and safe handover

The interactive prototype includes an additional evidence-comparison
and routing stage. For each finding, it compares image-model indications
with explicit report-text evidence when both modalities are usable.

| Condition | Comparison | Route |
|---|---|---|
| Image and text indications match | Agreement | ACT |
| Image and text indications differ | Potential Disagreement | HAND OVER |
| Image evidence is missing or rejected | Insufficient Evidence | GATHER |
| No explicit Present/Absent text evidence | Insufficient Evidence | GATHER |

The comparison uses an operational image-score threshold of 0.5.
This threshold is not a calibrated probability or a clinical decision
threshold. ACT means an evidence summary only; it does not authorize
clinical action. HAND OVER flags a potential disagreement for human
review, while GATHER requests additional or better evidence.

This interactive routing logic is a research-prototype feature.
It has been exercised with synthetic examples and missing/degraded-input
tests, but has not been clinically validated.

## 2. Dataset and Evaluation Cohorts

**Dataset:** Indiana University Chest X-ray (IU X-Ray)  
**Source:** Open-i, U.S. National Library of Medicine (NLM).

The project used two distinct evaluation cohorts.

### Initial development subset

| Component | Count |
|---|---:|
| Unique reports | 50 |
| Chest X-ray images | 106 |
| Image-pathology prediction rows | 848 |
| Findings analyzed | 8 |

The 50 reports were split at report level:

| Split | Reports |
|---|---:|
| Training | 30 |
| Validation | 10 |
| Test | 10 |
| **Total** | **50** |

This small subset supported initial development and exploratory experiments. It is not statistically representative of the full dataset.

### Full frontal-image evaluation

A separate full evaluation used strictly frontal images, excluding images classified as both frontal and lateral in the view-label lists.

| Component | Count |
|---|---:|
| Strict frontal images processed | 3,818 |
| Reports represented by frontal images | 3,690 |
| Failed image inferences | 0 |
| Explicitly labelled report-pathology rows | 7,455 |
| Unique reports in agreement analysis | 3,014 |

The agreement analysis includes seven findings with explicit Present or Absent text labels. Infiltration is excluded because it had no explicit labels in this evaluation. Not Mentioned cases are excluded from agreement calculations.

### Main report-level agreement result

Image scores from images belonging to the same report and finding were averaged. The mean score was converted to a binary image label using an operational threshold of 0.5. This label was compared with the corresponding rule-extracted report-text label (Present = 1, Absent = 0).

| Measure | Result |
|---|---:|
| Report-pathology rows | 7,455 |
| Unique reports | 3,014 |
| Agreement | 82.68% |
| Disagreement | 17.32% |

**Interpretation:** This is agreement with labels automatically extracted from the corresponding radiology reports. Those labels are not independent expert annotations or an external clinical reference standard. The result must not be interpreted as diagnostic accuracy, clinical validity, or evidence of clinical benefit. DenseNet outputs are uncalibrated model scores; the 0.5 threshold is not a calibrated probability cutoff.

Additional evaluation includes report-clustered bootstrap intervals, quality/agreement association analysis, matched-coverage comparisons with random selection, missing-modality scenarios, image-degradation experiments, latency measurements, and qualitative disagreement review.

The results do not establish that quality-based selection consistently outperforms random selection or that the gating method improves on text-only decisions.

See `docs/experiment_log.md`, `docs/methodology.md`, and `docs/dataset_documentation.md` for details and limitations.

The system's intended use, safety boundaries, privacy considerations,
and deployment limitations are documented in `docs/system_card.md`.
Observed and anticipated failure scenarios, stress-test results, and
regression-test recommendations are documented in
`docs/failure_analysis.md`.

## 3. Data Preparation

The original IU X-Ray data must be obtained separately from Open-i. Raw images, XML reports, and intermediate prediction files are not included in this repository. Users must obtain the dataset independently and comply with its access and usage conditions.

Expected raw-data structure:

    data/
    └── raw/
        └── iu_xray/
            ├── images/
            └── reports/
                └── ecgen-radiology/

See `docs/dataset_documentation.md` for dataset and view-selection details.

## 4. Installation

Clone the repository:

    git clone https://github.com/germeengehad/MedVerify
    cd MedVerify

Create and activate a virtual environment:

    python -m venv .venv
    source .venv/bin/activate

Install PyTorch according to your system and the official PyTorch installation instructions, then install the project dependencies:

    pip install -r requirements.txt

The full frontal inference run recorded for this project was executed on **CPU** because CUDA was not available at runtime. The installed PyTorch build included CUDA 13.2 support, but `torch.cuda.is_available()` returned `False`. CPU inference is therefore the environment actually used for the reported full run. Execution time will vary by hardware.

## Live Demo

**Public application:** https://medverify-demo.streamlit.app/

The hosted application is provided through Streamlit Community Cloud.
It is intended for academic demonstration and research evaluation only.
It is not a clinical diagnostic service. Use synthetic or appropriately
de-identified inputs only; do not upload patient-identifiable information.

## 5. Running the Demo

From the project root:

    streamlit run app/app.py

The application is an academic demonstration. Its outputs are not clinical recommendations.

## 6. Docker Deployment

The application can be run locally in an isolated CPU-based Docker
container.

Build and start the application:

    docker compose up --build -d

Open the application in your browser:

    http://localhost:8501

Check container health:

    docker compose ps

View application logs:

    docker compose logs -f medverify

Stop the application:

    docker compose down

The Docker image installs CPU-based PyTorch dependencies. The pretrained
image model is downloaded on first use and cached in a persistent Docker
volume. Subsequent runs reuse the cached model.

This is a local demonstration deployment, not a public production service.
Use only synthetic or appropriately de-identified inputs. Do not upload
patient-identifiable information.

## 7. Reproducing the Report-Level Agreement Table

The reproducibility script rebuilds the report-level analysis table from the full-frontal prediction file and image-quality file:

    python src/evaluation/build_report_level_agreement.py

By default, it writes `results_public/report_level_quality_agreement.csv`.

Required input files:

- `results/full_frontal_baseline_predictions.csv`
- `results/image_quality.csv`

These intermediate files are generated during the data and inference workflow and are not distributed in this repository.

The script checks required columns, validates the image-quality join, and stops if a report-pathology group contains conflicting text statuses. Its output was verified to be exactly identical to the previously generated analysis table.

## 8. Project Structure

    MedVerify/
    ├── app/
    │   └── app.py
    ├── docs/
    │   ├── dataset_documentation.md
    │   ├── environment.txt
    │   ├── experiment_log.md
    │   ├── failure_analysis.md
    │   ├── methodology.md
    │   └── system_card.md
    ├── results_public/
    │   └── figures/
    ├── src/
    │   ├── evaluation/
    │   │   ├── build_report_level_agreement.py
    │   │   ├── report_clustered_bootstrap.py
    │   │   ├── matched_coverage_ablation.py
    │   │   └── run_full_frontal_inference.py
    │   ├── medverify/
    │   └── models/
    ├── .gitignore
    ├── README.md
    └── requirements.txt

This structure highlights the main application, documentation, and evaluation components. Additional scripts and local data/results may exist in the working environment. Raw data, intermediate files, and model weights should not be committed.

## 9. Limitations and Future Work

Current limitations include:

- Text labels are extracted automatically from the same reports used as the text modality; they are not independent expert ground truth.
- The text parser is rule-based and may miss complex wording, uncertainty, and qualified statements.
- DenseNet scores are uncalibrated, and the binary 0.5 threshold is operational rather than clinically validated.
- Image-quality indicators are simple proxies and have not been clinically validated.
- Quality/agreement analyses did not show a convincing monotonic association.
- Quality-based selection did not demonstrate a consistent advantage over matched-coverage random selection.
- Missing-modality experiments use a small exploratory sample.
- No clinical validation or prospective evaluation has been performed.

Future work may investigate independently annotated reference labels, stronger medical-language models, calibrated image outputs, larger external datasets, and more rigorous evaluation of abstention and evidence selection.

## 10. Ethical and Safety Considerations

MedVerify is intended strictly for academic research and educational demonstration. It does not provide medical advice, establish a diagnosis, or replace professional clinical judgment. Do not use it to make patient-care decisions. Raw dataset files and model weights are not included; users must respect the dataset's original access, privacy, and usage conditions.
