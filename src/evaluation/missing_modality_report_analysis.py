from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
INPUT = PROJECT_DIR / "results/missing_modality/missing_modality_detailed.csv"
OUTPUT_DIR = PROJECT_DIR / "results/missing_modality"

df = pd.read_csv(INPUT)

# Count pathology-level outcomes within each report.
report_summary = (
    df.groupby(
        ["scenario", "threshold", "report_id", "evidence_status"]
    )
    .size()
    .unstack(fill_value=0)
)

statuses = [
    "Both Modalities Available",
    "Image Only",
    "Text Only",
    "Abstain - Insufficient Evidence"
]

for status in statuses:
    if status not in report_summary.columns:
        report_summary[status] = 0

report_summary = report_summary[statuses].reset_index()

report_summary["total_findings"] = report_summary[statuses].sum(axis=1)

for status in statuses:
    safe_name = status.lower().replace(" ", "_").replace("-", "")
    report_summary[f"{safe_name}_percent"] = (
        report_summary[status] /
        report_summary["total_findings"] * 100
    ).round(2)

report_summary.to_csv(
    OUTPUT_DIR / "missing_modality_report_level.csv",
    index=False
)

# Aggregate across reports, giving every report equal weight.
summary_rows = []

for (scenario, threshold), group in report_summary.groupby(
    ["scenario", "threshold"]
):
    for status in statuses:
        safe_name = status.lower().replace(" ", "_").replace("-", "")
        percent_col = f"{safe_name}_percent"

        summary_rows.append({
            "scenario": scenario,
            "threshold": threshold,
            "evidence_status": status,
            "reports_with_status": int((group[status] > 0).sum()),
            "total_reports": group["report_id"].nunique(),
            "mean_findings_per_report": round(group[status].mean(), 2),
            "mean_percentage_per_report": round(
                group[percent_col].mean(), 2
            )
        })

aggregate = pd.DataFrame(summary_rows)

aggregate.to_csv(
    OUTPUT_DIR / "missing_modality_report_summary.csv",
    index=False
)

print("\n========== REPORT-LEVEL MISSING MODALITY ==========")

for (scenario, threshold), group in report_summary.groupby(
    ["scenario", "threshold"]
):
    print(f"\n--- {scenario} | {threshold} ---")
    print(f"Reports: {group.report_id.nunique()}")
    print("Mean findings per report:")
    print(group[statuses].mean().round(2).to_string())

print("\nSaved:")
print(OUTPUT_DIR / "missing_modality_report_level.csv")
print(OUTPUT_DIR / "missing_modality_report_summary.csv")
