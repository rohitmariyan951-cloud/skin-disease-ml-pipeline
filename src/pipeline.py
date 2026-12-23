"""Pure-Python baseline ML classification & evaluation pipeline.

Educational architecture demo inspired by the final-year project:
'AI-Based Skin Disease Detection & Dermatology Recommendation System'.

Note: Uses synthetic numerical feature vectors (not real medical images)
so anyone can clone and verify the evaluation pipeline with zero dependencies.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

CLASS_LABELS = ["pattern_a", "pattern_b", "pattern_c"]


@dataclass
class Sample:
    features: list[float]
    label: str


def generate_synthetic_dataset(per_class: int = 80, seed: int = 42) -> list[Sample]:
    rng = random.Random(seed)
    centers = {
        "pattern_a": [0.25, 0.80, 0.30, 0.55],
        "pattern_b": [0.78, 0.32, 0.72, 0.40],
        "pattern_c": [0.48, 0.50, 0.85, 0.82],
    }
    data: list[Sample] = []
    for label, center in centers.items():
        for _ in range(per_class):
            vec = [max(0.0, min(1.0, c + rng.gauss(0.0, 0.14))) for c in center]
            data.append(Sample(features=vec, label=label))
    rng.shuffle(data)
    return data


def stratified_split(
    data: list[Sample], test_ratio: float = 0.25, seed: int = 42
) -> tuple[list[Sample], list[Sample]]:
    rng = random.Random(seed)
    grouped: dict[str, list[Sample]] = {label: [] for label in CLASS_LABELS}
    for row in data:
        grouped[row.label].append(row)

    train: list[Sample] = []
    test: list[Sample] = []
    for label in CLASS_LABELS:
        bucket = grouped[label][:]
        rng.shuffle(bucket)
        cutoff = int(len(bucket) * (1.0 - test_ratio))
        train.extend(bucket[:cutoff])
        test.extend(bucket[cutoff:])
    return train, test


def fit_centroids(train: list[Sample]) -> dict[str, list[float]]:
    centroids: dict[str, list[float]] = {}
    dim = len(train[0].features)
    for label in CLASS_LABELS:
        rows = [s.features for s in train if s.label == label]
        centroids[label] = [sum(r[i] for r in rows) / len(rows) for i in range(dim)]
    return centroids


def predict_one(features: list[float], centroids: dict[str, list[float]]) -> str:
    best_label = CLASS_LABELS[0]
    best_dist = float("inf")
    for label, center in centroids.items():
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(features, center)))
        if dist < best_dist:
            best_dist = dist
            best_label = label
    return best_label


def evaluate(test: list[Sample], centroids: dict[str, list[float]]) -> dict[str, object]:
    matrix = {t: {p: 0 for p in CLASS_LABELS} for t in CLASS_LABELS}
    correct = 0
    for sample in test:
        pred = predict_one(sample.features, centroids)
        matrix[sample.label][pred] += 1
        if pred == sample.label:
            correct += 1

    per_class: dict[str, dict[str, float]] = {}
    for label in CLASS_LABELS:
        tp = matrix[label][label]
        fp = sum(matrix[other][label] for other in CLASS_LABELS if other != label)
        fn = sum(matrix[label][other] for other in CLASS_LABELS if other != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class[label] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
        }

    return {
        "accuracy": round(correct / len(test), 4),
        "total_test": len(test),
        "correct": correct,
        "confusion_matrix": matrix,
        "per_class": per_class,
    }
