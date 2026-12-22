from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "results_public/report_level_quality_agreement.csv"
OUTPUT = ROOT / "results_public/bootstrap_confidence_intervals.csv"

N_BOOTSTRAP = 2000
SEED = 42

def main():
    df = pd.read_csv(INPUT)

    required = {"report_id", "pathology", "agreement", "error"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.dropna(subset=["report_id", "pathology", "agreement"])
    df["agreement"] = pd.to_numeric(df["agreement"])
    df["error"] = pd.to_numeric(df["error"])

    # Aggregate rows within each report and pathology.
    grouped = (
        df.groupby(["report_id", "pathology"])["agreement"]
        .agg(["sum", "count"])
        .reset_index()
    )

    reports = sorted(df["report_id"].unique())
    pathologies = sorted(df["pathology"].unique())

    report_index = {r: i for i, r in enumerate(reports)}
    pathology_index = {p: i for i, p in enumerate(pathologies)}

    n_reports = len(reports)
    n_pathologies = len(pathologies)

    sums = np.zeros((n_reports, n_pathologies), dtype=float)
    counts = np.zeros((n_reports, n_pathologies), dtype=float)

    for row in grouped.itertuples(index=False):
        i = report_index[row.report_id]
        j = pathology_index[row.pathology]
        sums[i, j] = row.sum
        counts[i, j] = row.count

    report_sums = sums.sum(axis=1)
    report_counts = counts.sum(axis=1)

    observed_agreement = report_sums.sum() / report_counts.sum()
    observed_disagreement = 1 - observed_agreement

    rng = np.random.default_rng(SEED)

    overall_draws = np.empty(N_BOOTSTRAP)
    pathology_draws = np.full(
        (N_BOOTSTRAP, n_pathologies), np.nan
    )

    for b in range(N_BOOTSTRAP):
        sampled = rng.integers(0, n_reports, size=n_reports)

        # Overall: sample complete report clusters.
        total_sum = report_sums[sampled].sum()
        total_count = report_counts[sampled].sum()
        overall_draws[b] = total_sum / total_count

        # Per pathology: preserve report-level clustering.
        sampled_sums = sums[sampled].sum(axis=0)
        sampled_counts = counts[sampled].sum(axis=0)

        valid = sampled_counts > 0
        pathology_draws[b, valid] = (
            sampled_sums[valid] / sampled_counts[valid]
        )

    results = []

    def add_result(name, n_rows, n_reports_used, estimate, draws):
        lower, upper = np.nanpercentile(draws, [2.5, 97.5])
        results.append({
            "pathology": name,
            "n_rows": int(n_rows),
            "n_reports": int(n_reports_used),
            "agreement": estimate,
            "ci_95_lower": lower,
            "ci_95_upper": upper,
            "bootstrap_iterations": N_BOOTSTRAP,
            "bootstrap_unit": "report_id",
        })

    add_result(
        "Overall",
        len(df),
        n_reports,
        observed_agreement,
        overall_draws,
    )

    for j, pathology in enumerate(pathologies):
        subset = df[df["pathology"] == pathology]
        estimate = subset["agreement"].mean()
        draws = pathology_draws[:, j]

        add_result(
            pathology,
            len(subset),
            subset["report_id"].nunique(),
            estimate,
            draws,
        )

    output_df = pd.DataFrame(results)
    output_df.to_csv(OUTPUT, index=False)

    print("\n===== REPORT-CLUSTERED BOOTSTRAP =====")
    print("Input rows:", len(df))
    print("Unique reports:", n_reports)
    print("Bootstrap iterations:", N_BOOTSTRAP)
    print("Random seed:", SEED)
    print("\n", output_df.to_string(index=False))
    print("\nOverall disagreement:", round(observed_disagreement, 4))
    print("Saved:", OUTPUT)

if __name__ == "__main__":
    main()
