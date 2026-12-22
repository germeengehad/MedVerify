import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results_public"
OUT = DATA / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "figure.figsize": (9, 5),
})

# 1. Report-derived label agreement with report-clustered bootstrap CIs
boot = pd.read_csv(DATA / "bootstrap_confidence_intervals.csv")
boot = boot[boot["pathology"].str.lower() != "overall"].copy()
boot = boot.sort_values("agreement")

fig, ax = plt.subplots()
x = boot["agreement"] * 100
lower = (boot["agreement"] - boot["ci_95_lower"]) * 100
upper = (boot["ci_95_upper"] - boot["agreement"]) * 100
ax.errorbar(x, boot["pathology"], xerr=[lower, upper],
            fmt="o", capsize=4)
ax.set_xlabel("Agreement with report-derived labels (%)")
ax.set_title("Agreement by pathology with report-clustered 95% CIs")
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "01_pathology_agreement_ci.png")
plt.close(fig)

# 2. Report-level image sharpness distribution and train-derived thresholds
agreement = pd.read_csv(DATA / "report_level_quality_agreement.csv")
sharp = agreement.drop_duplicates("report_id")["sharpness"].dropna()

with open(DATA / "quality_params.json") as f:
    params = json.load(f)

q10 = params["raw_sharpness"]["q10_gating_threshold"]
q25 = params["raw_sharpness"]["q25_gating_threshold"]

fig, ax = plt.subplots()
ax.hist(sharp, bins=35, edgecolor="black", alpha=0.75)
ax.axvline(q10, linestyle="--", linewidth=2,
           label=f"Q10 threshold = {q10:.2f}")
ax.axvline(q25, linestyle=":", linewidth=2,
           label=f"Q25 threshold = {q25:.2f}")
ax.set_xlabel("Laplacian sharpness")
ax.set_ylabel("Number of reports")
ax.set_title("Image sharpness distribution (evaluation: n=3,014 reports)")
ax.legend()
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()
fig.savefig(OUT / "02_sharpness_distribution_thresholds.png")
plt.close(fig)

# 3. Quality-based risk versus matched-coverage random selection
comparison = pd.read_csv(DATA / "matched_coverage_comparison.csv")

fig, ax = plt.subplots()
for metric, group in comparison.groupby("metric"):
    group = group.sort_values("quality_actual_coverage")
    x = group["quality_actual_coverage"] * 100
    y = group["quality_risk"] * 100
    ax.plot(x, y, marker="o", label=f"{metric} quality-based")
    ax.plot(group["random_actual_coverage"] * 100,
            group["random_risk_mean"] * 100,
            linestyle="--", alpha=0.8, label=f"{metric} random mean")
    ax.fill_between(
        group["random_actual_coverage"] * 100,
        group["random_risk_p025"] * 100,
        group["random_risk_p975"] * 100,
        alpha=0.10
    )

ax.set_xlabel("Coverage (%)")
ax.set_ylabel("Disagreement risk (%)")
ax.set_title("Risk–coverage comparison against matched random selection")
ax.grid(alpha=0.25)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "03_risk_coverage_random_comparison.png")
plt.close(fig)

# 4. Evidence availability under modality-missing scenarios
missing = pd.read_csv(DATA / "missing_modality_summary.csv")

statuses = [
    "Both Modalities Available",
    "Image Only",
    "Text Only",
    "Abstain - Insufficient Evidence",
]
scenarios = ["Complete", "Missing Image", "Missing Text", "Both Missing"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, threshold in zip(axes, ["Q10", "Q25"]):
    subset = missing[missing["threshold"] == threshold]
    pivot = subset.pivot_table(
        index="scenario",
        columns="evidence_status",
        values="row_percentage",
        fill_value=0
    ).reindex(scenarios)

    bottom = pd.Series(0.0, index=pivot.index)
    for status in statuses:
        values = pivot[status] if status in pivot.columns else 0
        ax.bar(pivot.index, values, bottom=bottom, label=status)
        bottom += values

    ax.set_title(f"{threshold} gating threshold")
    ax.set_ylabel("Rows (%)")
    ax.tick_params(axis="x", rotation=25)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.2)

axes[1].legend(
    title="Evidence status",
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    fontsize=8
)
fig.suptitle("Evidence status under modality-missing scenarios (10 reports per scenario)")
fig.tight_layout()
fig.savefig(OUT / "04_missing_modality_evidence_status.png")
plt.close(fig)

print("Created figures:")
for path in sorted(OUT.glob("*.png")):
    print(f"{path.relative_to(ROOT)} ({path.stat().st_size / 1024:.1f} KB)")
