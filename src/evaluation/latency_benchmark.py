import os
import sys
import time
import resource
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from models.text_model import analyze_report
from evaluation.image_quality import assess_image_quality

IMAGE = ROOT / "data/sample/test_xray.png"
REPORT = """
The cardiac silhouette is mildly enlarged.
No pleural effusion.
No evidence of pneumothorax.
Mild bibasilar atelectatic changes.
"""

N_RUNS = 100

def measure(name, fn):
    times = []

    for _ in range(5):
        fn()

    for _ in range(N_RUNS):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)

    q1, median, q3 = np.percentile(times, [25, 50, 75])

    return {
        "stage": name,
        "runs": N_RUNS,
        "median_seconds": median,
        "Q1_seconds": q1,
        "Q3_seconds": q3,
        "IQR_seconds": q3 - q1,
    }

def main():
    if not IMAGE.exists():
        raise FileNotFoundError(IMAGE)

    print("Running lightweight component benchmark...")

    results = [
        measure(
            "Text parsing",
            lambda: analyze_report(REPORT)
        ),
        measure(
            "Image quality assessment",
            lambda: assess_image_quality(IMAGE)
        ),
    ]

    df = pd.DataFrame(results)

    output = ROOT / "results_public/latency_benchmark.csv"
    df.to_csv(output, index=False)

    peak_memory = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss / 1024

    print("\n", df.to_string(index=False))
    print("\nPeak process memory MB:", round(peak_memory, 2))
    print("CPU logical cores:", os.cpu_count())
    print("Torch CUDA available:", torch.cuda.is_available())
    print("Saved:", output)

if __name__ == "__main__":
    main()
