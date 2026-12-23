"""Run the end-to-end classification & evaluation demo pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from src.pipeline import (
    CLASS_LABELS,
    evaluate,
    fit_centroids,
    generate_synthetic_dataset,
    stratified_split,
)

OUT_PATH = Path(__file__).resolve().parent / "metrics.json"


def main() -> None:
    dataset = generate_synthetic_dataset(per_class=80, seed=42)
    train, test = stratified_split(dataset, test_ratio=0.25, seed=42)
    centroids = fit_centroids(train)
    report = evaluate(test, centroids)

    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== Classification Pipeline Demo (Synthetic Data) ===")
    print(f"Train samples: {len(train)} | Test samples: {len(test)}")
    print(f"Demo Accuracy: {report['accuracy'] * 100:.2f}% ({report['correct']}/{report['total_test']})")
    print("\nConfusion Matrix (rows=true, cols=pred):")
    header = "           " + "  ".join(f"{lbl:>9}" for lbl in CLASS_LABELS)
    print(header)
    matrix = report["confusion_matrix"]
    for true_lbl in CLASS_LABELS:
        vals = "  ".join(f"{matrix[true_lbl][pred_lbl]:>9}" for pred_lbl in CLASS_LABELS)
        print(f"{true_lbl:>10} {vals}")

    print("\nPer-Class Metrics:")
    for lbl, m in report["per_class"].items():
        print(f"  {lbl}: precision={m['precision']:.3f}  recall={m['recall']:.3f}  f1={m['f1']:.3f}")
    print(f"\nSaved metrics -> {OUT_PATH.name}")


if __name__ == "__main__":
    main()
