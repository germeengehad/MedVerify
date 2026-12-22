import numpy as np
import pandas as pd

INPUT = "results_public/report_level_quality_agreement.csv"
OUTPUT = "results_public/matched_coverage_ablation.csv"

df = pd.read_csv(INPUT)

metrics = ["sharpness", "contrast", "brightness"]
coverages = np.arange(1.0, 0.49, -0.05)
N_RANDOM = 100

# One group per report: all its labelled pathologies stay together.
reports = (
    df.groupby("report_id")
      .agg(
          n_rows=("agreement", "size"),
          agreements=("agreement", "sum"),
          sharpness=("sharpness", "mean"),
          contrast=("contrast", "mean"),
          brightness=("brightness", "mean")
      )
      .reset_index()
)

total_rows = int(reports.n_rows.sum())


def evaluate_prefix(ordered_reports, target_rows):
    """Select the prefix whose row count is closest to the target."""
    cumulative = ordered_reports.n_rows.cumsum().to_numpy()
    candidates = np.concatenate(([0], cumulative))
    k = int(np.argmin(np.abs(candidates - target_rows)))

    if k == 0:
        k = 1

    selected = ordered_reports.iloc[:k]
    n = int(selected.n_rows.sum())
    agreements = int(selected.agreements.sum())

    return {
        "n_rows": n,
        "reports_retained": len(selected),
        "coverage": n / total_rows,
        "agreement": agreements / n,
        "risk": 1 - agreements / n
    }


records = []

for metric in metrics:
    # Higher metric values are retained; lower values are abstained.
    quality_order = reports.sort_values(
        metric, ascending=False
    ).reset_index(drop=True)

    for target_coverage in coverages:
        target_rows = round(total_rows * target_coverage)

        q = evaluate_prefix(quality_order, target_rows)

        records.append({
            "metric": metric,
            "strategy": "quality_based",
            "target_coverage": target_coverage,
            **q
        })

        random_results = []

        for seed in range(N_RANDOM):
            random_order = reports.sample(
                frac=1,
                random_state=seed
            ).reset_index(drop=True)

            result = evaluate_prefix(random_order, target_rows)
            random_results.append(result)

            records.append({
                "metric": metric,
                "strategy": "random",
                "seed": seed,
                "target_coverage": target_coverage,
                **result
            })

        random_risks = [x["risk"] for x in random_results]

        print(
            f"{metric:10s} | target={target_coverage:.0%} "
            f"| actual={q['coverage']:.2%} "
            f"| quality risk={q['risk']:.4f} "
            f"| random mean={np.mean(random_risks):.4f} "
            f"| random 95% range="
            f"[{np.percentile(random_risks, 2.5):.4f}, "
            f"{np.percentile(random_risks, 97.5):.4f}]"
        )

results = pd.DataFrame(records)
results.to_csv(OUTPUT, index=False)

# Compact comparison table
quality = results[results.strategy == "quality_based"][
    ["metric", "target_coverage", "coverage", "risk"]
].rename(columns={
    "coverage": "quality_actual_coverage",
    "risk": "quality_risk"
})

random = (
    results[results.strategy == "random"]
    .groupby(["metric", "target_coverage"])
    .agg(
        random_actual_coverage=("coverage", "mean"),
        random_risk_mean=("risk", "mean"),
        random_risk_std=("risk", "std"),
        random_risk_p025=("risk", lambda x: x.quantile(.025)),
        random_risk_p975=("risk", lambda x: x.quantile(.975))
    )
    .reset_index()
)

comparison = quality.merge(
    random,
    on=["metric", "target_coverage"]
)

comparison["risk_difference"] = (
    comparison.quality_risk - comparison.random_risk_mean
)

comparison.to_csv(
    "results_public/matched_coverage_comparison.csv",
    index=False
)

print("\n===== FINAL COMPARISON =====")
print(comparison.round(4).to_string(index=False))

print("\nSaved:")
print(OUTPUT)
print("results_public/matched_coverage_comparison.csv")
print("\nReports:", len(reports))
print("Labelled report-pathology rows:", total_rows)
print("Random seeds:", N_RANDOM)
