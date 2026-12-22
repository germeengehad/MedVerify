from pathlib import Path
import sys
import tempfile

import streamlit as st
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from medverify.pipeline import MedVerifyPipeline


st.set_page_config(
    page_title="MedVerify | Medical AI Dashboard",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -------------------- DESIGN SYSTEM --------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #08131f;
    --panel: #101f2d;
    --panel2: #142838;
    --border: #263d4d;
    --muted: #91a7b7;
    --text: #edf5f8;
    --teal: #45d2c0;
    --blue: #59a9df;
}

.stApp {
    background-color: #08131f;
    background-image:
        url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='420' height='360' viewBox='0 0 420 360'%3E%3Cg fill='none' stroke='%2368d9d0' stroke-width='1.5' opacity='.16'%3E%3Cpath d='M45 65h12l8-15 12 30 10-20h15'/%3E%3Cpath d='M300 45c-12 0-20 10-20 21 0 18 20 32 20 32s20-14 20-32c0-11-8-21-20-21z'/%3E%3Cpath d='M290 65h7l4-9 6 18 5-9h7'/%3E%3Cpath d='M95 210v-22m-11 11h22' stroke-width='3'/%3E%3Cpath d='M335 190c-18 0-25 14-25 28s7 28 25 28 25-14 25-28-7-28-25-28z'/%3E%3Cpath d='M335 198v40m-12-20h24'/%3E%3Cpath d='M175 75c25 15 25 35 0 50s-25 35 0 50m20-100c-25 15-25 35 0 50s25 35 0 50M175 85h20m-20 30h20m-20 30h20'/%3E%3Ccircle cx='75' cy='300' r='17'/%3E%3Cpath d='M65 300h20m-10-10v20'/%3E%3Cpath d='M280 285h10l7-13 11 27 9-14h18'/%3E%3C/g%3E%3C/svg%3E"),
        radial-gradient(ellipse at 80% 0%, rgba(27,103,119,.16), transparent 35%),
        linear-gradient(145deg, #08131f, #0a1825 55%, #0c202d);
    background-size: 420px 360px, cover, cover;
    background-repeat: repeat, no-repeat, no-repeat;
    background-attachment: fixed;
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1500px;
    padding: 2rem 3rem 3rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

section[data-testid="stSidebar"] {
    background: #0b1926;
    border-right: 1px solid #203646;
}

section[data-testid="stSidebar"] > div {
    padding-top: 2rem;
}

h1, h2, h3, p, label {
    font-family: 'DM Sans', sans-serif;
}

h1, h2, h3 {
    color: #edf5f8 !important;
}

p, label, .stCaption {
    color: #a9bdca;
}

.brand {
    font-family: 'Manrope', sans-serif;
    font-size: 25px;
    font-weight: 800;
    letter-spacing: -1px;
    color: #f4fbff;
    padding: 8px 0 2px;
}

.brand span {
    color: var(--teal);
}

.sidebar-caption {
    color: #718b9c;
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 700;
    text-transform: uppercase;
    margin-bottom: 28px;
}

.sidebar-section {
    color: #6f899a;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.8px;
    margin: 25px 0 10px;
}

.sidebar-card {
    background: #112535;
    border: 1px solid #294354;
    border-radius: 13px;
    padding: 14px;
    margin: 10px 0;
}

.sidebar-card-title {
    color: #dcebf2;
    font-size: 13px;
    font-weight: 700;
    margin-bottom: 5px;
}

.sidebar-card-text {
    color: #8da7b7;
    font-size: 11px;
    line-height: 1.7;
}

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(115deg, #122b3d 0%, #153d4d 60%, #15545b 100%);
    border: 1px solid #2d6570;
    border-radius: 22px;
    padding: 30px 34px;
    margin-bottom: 27px;
    box-shadow: 0 15px 45px rgba(0,0,0,.16);
}

.hero:after {
    content: "✚";
    position: absolute;
    right: 65px;
    top: -45px;
    font-size: 190px;
    font-weight: 800;
    color: rgba(120,235,218,.055);
}

.hero-kicker {
    color: #69ded0;
    font-size: 10px;
    letter-spacing: 2.5px;
    font-weight: 800;
    margin-bottom: 12px;
}

.hero-title {
    color: #ffffff;
    font-family: 'Manrope', sans-serif;
    font-size: 42px;
    line-height: 1.2;
    font-weight: 800;
    letter-spacing: -1.8px;
}

.hero-description {
    color: #bad0dc;
    font-size: 14px;
    line-height: 1.8;
    max-width: 740px;
    margin-top: 12px;
}

.hero-chip {
    display: inline-block;
    margin: 17px 7px 0 0;
    padding: 6px 11px;
    border-radius: 20px;
    border: 1px solid rgba(109,226,210,.28);
    background: rgba(71,205,188,.10);
    color: #9aeee2;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: .5px;
}

.top-status {
    display: flex;
    justify-content: flex-end;
    align-items: center;
    gap: 8px;
    color: #8ca6b6;
    font-size: 11px;
    font-weight: 700;
    margin-bottom: 12px;
}

.status-dot {
    height: 7px;
    width: 7px;
    background: #45d2a7;
    border-radius: 50%;
    display: inline-block;
    box-shadow: 0 0 10px #45d2a7;
}

.section-heading {
    font-size: 19px;
    font-weight: 800;
    color: #eaf4f8;
    margin: 25px 0 4px;
}

.section-subtitle {
    font-size: 12px;
    color: #819aaa;
    margin-bottom: 17px;
}

.panel {
    background: linear-gradient(145deg, #112433, #102130);
    border: 1px solid #294252;
    border-radius: 17px;
    padding: 21px;
    min-height: 100%;
}

.panel-heading {
    color: #e8f3f7;
    font-size: 15px;
    font-weight: 800;
    margin-bottom: 5px;
}

.panel-description {
    color: #849eae;
    font-size: 11px;
    margin-bottom: 17px;
}

.panel-icon {
    display: inline-flex;
    width: 34px;
    height: 34px;
    justify-content: center;
    align-items: center;
    border-radius: 10px;
    background: rgba(69,210,192,.12);
    color: #64dfd0;
    margin-bottom: 12px;
    font-size: 17px;
}

div[data-testid="stFileUploader"] {
    background: #0b1b29;
    border: 1px dashed #3a6474;
    border-radius: 13px;
    padding: 13px;
}

div[data-testid="stFileUploader"]:hover {
    border-color: #52d2c2;
}

.stTextArea textarea {
    background: #0b1b29 !important;
    color: #eaf4f8 !important;
    border: 1px solid #294858 !important;
    border-radius: 12px !important;
    font-size: 13px !important;
}

.stTextArea textarea:focus {
    border-color: #45cabb !important;
    box-shadow: 0 0 0 1px #45cabb !important;
}

.stButton > button {
    width: 100%;
    min-height: 48px;
    background: linear-gradient(95deg, #16a99e, #238eb9);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: 800;
    font-size: 13px;
    letter-spacing: .3px;
    transition: .2s ease;
}

.stButton > button:hover {
    background: linear-gradient(95deg, #25c5b5, #37a9d1);
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(32,180,170,.2);
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #142c3d, #102333);
    border: 1px solid #2a4657;
    border-radius: 15px;
    padding: 17px 19px;
}

div[data-testid="stMetricLabel"] {
    color: #93adbc;
    font-size: 11px;
    font-weight: 700;
}

div[data-testid="stMetricValue"] {
    color: #6de0d0;
    font-size: 27px;
    font-weight: 800;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #2a4556;
    border-radius: 13px;
    overflow: hidden;
}

div[data-testid="stExpander"] {
    background: #112535;
    border: 1px solid #2a4556;
    border-radius: 12px;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

div[data-testid="stImage"] img {
    border-radius: 11px;
}

hr {
    border-color: #263e4e;
}

.footer {
    text-align: center;
    color: #60798a;
    font-size: 10px;
    padding: 22px 0 5px;
    letter-spacing: .5px;
}

@media (max-width: 800px) {
    .block-container {
        padding: 1rem;
    }
    .hero-title {
        font-size: 32px;
    }
}
</style>
""", unsafe_allow_html=True)


# -------------------- BACKEND --------------------

@st.cache_resource(show_spinner="Loading the chest X-ray model...")
def load_pipeline():
    return MedVerifyPipeline()


def format_score(value):
    return "—" if value is None else f"{value:.4f}"


def status_badge(status):
    if status == "Both Modalities Available":
        return "🟢 Both modalities"
    if status == "Image Only":
        return "🔵 Image only"
    if status == "Text Only":
        return "🟡 Text only"
    return "🔴 Abstain"


# -------------------- SIDEBAR --------------------

with st.sidebar:
    st.markdown(
        '<div class="brand">Med<span>Verify</span> ✚</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sidebar-caption">Medical AI research platform</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-section">WORKSPACE</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-card">'
        '<div class="sidebar-card-title">◈ Evidence Assessment</div>'
        '<div class="sidebar-card-text">Multimodal chest X-ray and report analysis</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-section">MODEL CONFIGURATION</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-card">'
        '<div class="sidebar-card-title">Image encoder</div>'
        '<div class="sidebar-card-text">TorchXRayVision · DenseNet121</div>'
        '</div>'
        '<div class="sidebar-card">'
        '<div class="sidebar-card-title">Text processor</div>'
        '<div class="sidebar-card-text">Rule-based finding extraction</div>'
        '</div>'
        '<div class="sidebar-card">'
        '<div class="sidebar-card-title">Quality-aware gating</div>'
        '<div class="sidebar-card-text">Sharpness thresholds · Q10 / Q25</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-section">ABOUT</div>', unsafe_allow_html=True)
    st.caption(
        "MedVerify is an academic research prototype. "
        "It does not provide clinical diagnoses."
    )
    st.markdown("---")
    st.caption("YZM5110 · Multimodal Learning")


# -------------------- MAIN HEADER --------------------

st.markdown(
    '<div class="top-status"><span class="status-dot"></span> '
    'RESEARCH ENVIRONMENT</div>',
    unsafe_allow_html=True,
)

st.markdown("""
<div class="hero">
    <div class="hero-kicker">MULTIMODAL MEDICAL AI · RESEARCH PROTOTYPE</div>
    <div class="hero-title">MedVerify</div>
    <div class="hero-description">
        Quality-Aware Multimodal Evidence Assessment.<br>
        Examine how visual evidence from chest X-rays aligns with findings
        extracted from radiology reports, with image-quality-aware gating
        and an explicit abstention mechanism.
    </div>
    <span class="hero-chip">CHEST X-RAY</span>
    <span class="hero-chip">REPORT UNDERSTANDING</span>
    <span class="hero-chip">EVIDENCE GATING</span>
</div>
""", unsafe_allow_html=True)


# -------------------- INPUT WORKSPACE --------------------

st.markdown('<div class="section-heading">Evidence workspace</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-subtitle">Provide the image and textual evidence to begin assessment.</div>',
    unsafe_allow_html=True,
)

col_image, col_report = st.columns([1, 1], gap="large")

with col_image:
    st.markdown("""
    <div class="panel">
        <div class="panel-icon">▧</div>
        <div class="panel-heading">Radiology images</div>
        <div class="panel-description">
            Upload one or multiple chest X-ray images (PNG / JPG / JPEG).
        </div>
    """, unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Choose image files",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        help="Images are processed in temporary storage.",
    )

    if uploaded_files:
        st.success(f"{len(uploaded_files)} image(s) ready for analysis.")
        preview_cols = st.columns(min(len(uploaded_files), 3))
        for index, uploaded_file in enumerate(uploaded_files):
            with preview_cols[index % len(preview_cols)]:
                st.image(
                    uploaded_file,
                    caption=uploaded_file.name,
                    use_container_width=True,
                )
    else:
        st.markdown(
            '<div style="color:#7893a4;font-size:12px;padding:12px 0;">'
            'No images selected yet.</div>',
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)


with col_report:
    st.markdown("""
    <div class="panel">
        <div class="panel-icon">≡</div>
        <div class="panel-heading">Radiology report</div>
        <div class="panel-description">
            Enter the Findings and Impression sections of the report.
        </div>
    """, unsafe_allow_html=True)

    report_text = st.text_area(
        "Report text",
        height=235,
        placeholder=(
            "Example:\n"
            "Findings: The cardiac silhouette is within normal limits. "
            "No pleural effusion or pneumothorax.\n\n"
            "Impression: No acute cardiopulmonary abnormality."
        ),
        label_visibility="collapsed",
        help="Supported findings are extracted as Present, Absent, or Not Mentioned.",
    )

    st.caption(
        "ⓘ Not Mentioned indicates unavailable text evidence, not a negative finding."
    )
    st.markdown("</div>", unsafe_allow_html=True)


st.markdown("<br>", unsafe_allow_html=True)

button_col, hint_col = st.columns([1, 2])
with button_col:
    analyze_clicked = st.button(
        "✦  RUN EVIDENCE ANALYSIS",
        type="primary",
        disabled=not uploaded_files and not report_text.strip(),
    )
with hint_col:
    st.caption(
        "The pretrained image model and report parser run locally. "
        "Uploaded files are stored temporarily during processing."
    )


# -------------------- ANALYSIS --------------------

if analyze_clicked:
    try:
        pipeline = load_pipeline()

        with st.spinner("Processing available evidence..."):
            image_paths = []

            if uploaded_files:
                with tempfile.TemporaryDirectory(
                    prefix="medverify_"
                ) as temp_dir:

                    for index, uploaded_file in enumerate(uploaded_files):
                        suffix = Path(uploaded_file.name).suffix.lower() or ".png"
                        temp_path = Path(temp_dir) / f"upload_{index}{suffix}"
                        temp_path.write_bytes(uploaded_file.getvalue())
                        image_paths.append(temp_path)

                    results = pipeline.analyze(image_paths, report_text)
            else:
                results = pipeline.analyze([], report_text)

        st.session_state["medverify_results"] = results
        st.session_state["medverify_input_names"] = (
            [file.name for file in uploaded_files]
            if uploaded_files else []
        )

    except Exception as exc:
        st.error(f"Analysis could not be completed: {exc}")


# -------------------- RESULTS DASHBOARD --------------------

results = st.session_state.get("medverify_results")

if results:
    st.markdown("---")
    st.markdown(
        '<div class="section-heading">Analysis overview</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">Image quality and model evidence summary.</div>',
        unsafe_allow_html=True,
    )

    quality = results["image_quality"]

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Images analyzed", results["number_of_images"])

    m2.metric(
        "Mean sharpness",
        f"{quality['mean_sharpness']:.2f}"
        if quality["mean_sharpness"] is not None else "N/A"
    )

    m3.metric(
        "Mean contrast",
        f"{quality['mean_contrast']:.2f}"
        if quality["mean_contrast"] is not None else "N/A"
    )

    m4.metric(
        "Mean brightness",
        f"{quality['mean_brightness']:.2f}"
        if quality["mean_brightness"] is not None else "N/A"
    )

    st.markdown(
        '<div class="section-heading">Finding-level evidence</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">'
        'Comparison of image-model scores, report findings, and quality-aware gating.'
        '</div>',
        unsafe_allow_html=True,
    )

    table_rows = []
    for item in results["findings"]:
        q10 = item["threshold_results"]["Q10"]
        q25 = item["threshold_results"]["Q25"]

        table_rows.append({
            "Finding": item["finding"],
            "Image score": format_score(item["image_score"]),
            "Report evidence": item["text_status"],
            "Q10 decision": status_badge(q10["evidence_status"]),
            "Q25 decision": status_badge(q25["evidence_status"]),
        })

    st.dataframe(
        pd.DataFrame(table_rows),
        use_container_width=True,
        hide_index=True,
        height=370,
    )

    st.markdown(
        '<div class="section-heading">Quality-aware gating comparison</div>',
        unsafe_allow_html=True,
    )

    qcol1, qcol2 = st.columns(2, gap="large")

    for column, threshold_name in [
        (qcol1, "Q10"),
        (qcol2, "Q25"),
    ]:
        with column:
            threshold_value = results["thresholds"][threshold_name]
            st.markdown(
                f"""
                <div class="panel">
                    <div class="panel-heading">{threshold_name} threshold</div>
                    <div style="font-size:30px;font-weight:800;color:#62d9cb;margin:8px 0;">
                        {threshold_value:.2f}
                    </div>
                    <div class="panel-description">
                        Minimum sharpness threshold for accepting image evidence.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            threshold_rows = []
            for item in results["findings"]:
                gate = item["threshold_results"][threshold_name]
                threshold_rows.append({
                    "Finding": item["finding"],
                    "Image gate": gate["image_gate"],
                    "Evidence": gate["evidence_status"],
                })

            st.dataframe(
                pd.DataFrame(threshold_rows),
                use_container_width=True,
                hide_index=True,
            )

    st.markdown(
        '<div class="section-heading">Cross-Modal Evidence & Safe Handover</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">'
        'Compares usable image and report evidence, then assigns a research-level routing status.'
        '</div>',
        unsafe_allow_html=True,
    )

    routing_rows = []
    for item in results["findings"]:
        q10 = item["threshold_results"]["Q10"]
        q25 = item["threshold_results"]["Q25"]

        routing_rows.append({
            "Finding": item["finding"],
            "Q10 comparison": q10["comparison"],
            "Q10 routing": q10["routing"],
            "Q25 comparison": q25["comparison"],
            "Q25 routing": q25["routing"],
            "Routing reason (Q25)": q25["routing_reason"],
        })

    st.dataframe(
        pd.DataFrame(routing_rows),
        use_container_width=True,
        hide_index=True,
        height=370,
    )

    st.info(
        "**Routing interpretation:** ACT = evidence summary only; "
        "GATHER = request missing or better-quality evidence; "
        "HAND OVER = potential cross-modal disagreement requiring human review."
    )

    st.caption(
        "The 0.5 image-score threshold is an operational comparison threshold, "
        "not a calibrated probability or a clinical decision threshold. "
        "Routing rules are experimental and have not been clinically validated."
    )

    with st.expander("Methodology and interpretation"):
        st.markdown("""
        - **Accepted:** Image sharpness meets the selected threshold.
        - **Rejected – Low Sharpness:** Image evidence is excluded by the quality gate.
        - **Both Modalities Available:** Usable image evidence and report text evidence exist.
        - **Image Only:** Image evidence is usable, but report text evidence is unavailable.
        - **Text Only:** Report text evidence is available, but image evidence is rejected or unavailable.
        - **Abstain:** Neither modality provides usable evidence for the finding.

        Image-model scores are raw model outputs and must not be interpreted
        as calibrated probabilities or standalone diagnoses.
        """)

    st.warning(
        "Research prototype only. Not intended for clinical diagnosis or "
        "independent medical decision-making."
    )


# -------------------- FOOTER --------------------

st.markdown("""
<div class="footer">
    MEDVERIFY · QUALITY-AWARE MULTIMODAL EVIDENCE ASSESSMENT
    <br><br>
    YZM5110 MULTIMODAL LEARNING · ACADEMIC RESEARCH PROTOTYPE
</div>
""", unsafe_allow_html=True)
