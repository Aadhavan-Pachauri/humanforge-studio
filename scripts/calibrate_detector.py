#!/usr/bin/env python3
"""Fit Platt calibration for the detector on labelled RAID sentences.

Uses the same sentence-splitting and scoring path as the live detector
(ClassifierDetector._predict_batch), so calibration matches inference.
Writes config/detector_calibration.json and prints before/after metrics.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

# Allow running as: .venv/bin/python scripts/calibrate_detector.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.chunking import split_sentences  # noqa: E402


def auroc(labels: list[int], scores: list[float]) -> float:
    pairs = sorted(zip(scores, labels, strict=False))
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if not n_pos or not n_neg:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    z = math.exp(x)
    return z / (1 + z)


def logit(p: float) -> float:
    p = max(1e-4, min(1 - 1e-4, p))
    return math.log(p / (1 - p))


def fit_platt(scores: list[float], labels: list[int], l2: float = 1e-3) -> tuple[float, float]:
    """Minimize NLL of sigmoid(a*logit(p)+b) with Newton-Raphson + tiny L2."""
    xs = [logit(s) for s in scores]
    a, b = 1.0, 0.0
    for _ in range(100):
        g_a = g_b = h_aa = h_ab = h_bb = 0.0
        for x, y in zip(xs, labels, strict=False):
            p = sigmoid(a * x + b)
            diff = p - y
            w = max(1e-7, p * (1 - p))
            g_a += diff * x
            g_b += diff
            h_aa += w * x * x
            h_ab += w * x
            h_bb += w
        g_a += l2 * (a - 1.0)
        g_b += l2 * b
        h_aa += l2
        h_bb += l2
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-12:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (h_aa * g_b - h_ab * g_a) / det
        a -= da
        b -= db
        if abs(da) + abs(db) < 1e-10:
            break
    return a, b


def doc_overall(cal_list: list[tuple[float, int]]) -> float:
    """Same 0.85*weighted mean + 0.15*p90 used by the app's detector."""
    weights = [max(1, w) for _, w in cal_list]
    mean = sum(c * w for (c, _), w in zip(cal_list, weights, strict=False)) / max(1, sum(weights))
    ordered = sorted(c for c, _ in cal_list)
    p90 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))]
    return 0.85 * mean + 0.15 * p90


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="data/calibration/raid_samples.jsonl")
    ap.add_argument("--output", default="config/detector_calibration.json")
    ap.add_argument("--per-doc", type=int, default=5)
    args = ap.parse_args()

    samples = [json.loads(line) for line in open(args.samples, encoding="utf-8") if line.strip()]
    print(f"Loaded {len(samples)} RAID samples")

    rows: list[dict] = []
    for doc_index, sample in enumerate(samples):
        text = sample["text"][:1400]
        picked = [text[s:e].strip() for s, e in split_sentences(text) if len(text[s:e].strip().split()) >= 8]
        if len(picked) > args.per_doc:
            idxs = [round(i * (len(picked) - 1) / (args.per_doc - 1)) for i in range(args.per_doc)]
            picked = [picked[i] for i in idxs]
        for sentence in picked:
            rows.append({
                "sentence": sentence, "label": sample["label"],
                "domain": sample.get("domain", ""), "doc_index": doc_index,
            })

    print(f"Scoring {len(rows)} sentences with raw detector...")
    from app.engines.detector import ClassifierDetector

    detector = ClassifierDetector()
    predictions = detector._predict_batch([r["sentence"] for r in rows])  # noqa: SLF001
    for row, pred in zip(rows, predictions, strict=False):
        row["raw"] = pred["ai"]

    labels = [r["label"] for r in rows]
    raw_scores = [r["raw"] for r in rows]
    pos, neg = sum(labels), len(labels) - sum(labels)
    raw_auc = auroc(labels, raw_scores)
    print(f"Raw sentence AUROC: {raw_auc:.4f}")
    for thr in (0.5, 0.7, 0.85, 0.9):
        tp = sum(1 for r in rows if r["label"] == 1 and r["raw"] >= thr)
        fp = sum(1 for r in rows if r["label"] == 0 and r["raw"] >= thr)
        print(f"  raw threshold {thr:.2f}: TPR {tp/pos:.3f}  FPR {fp/neg:.3f}")

    a, b = fit_platt(raw_scores, labels)
    print(f"\nFitted Platt: a={a:.4f}, b={b:.4f}")
    calibrated = [sigmoid(a * logit(s) + b) for s in raw_scores]
    cal_auc = auroc(labels, calibrated)
    print(f"Calibrated sentence AUROC: {cal_auc:.4f}")
    for thr in (0.5, 0.7, 0.85, 0.9):
        tp = sum(1 for r, c in zip(rows, calibrated, strict=False) if r["label"] == 1 and c >= thr)
        fp = sum(1 for r, c in zip(rows, calibrated, strict=False) if r["label"] == 0 and c >= thr)
        print(f"  calibrated threshold {thr:.2f}: TPR {tp/pos:.3f}  FPR {fp/neg:.3f}")

    doc_groups: dict[int, list[tuple[float, int]]] = {}
    doc_labels: dict[int, int] = {}
    for row, cal in zip(rows, calibrated, strict=False):
        doc_groups.setdefault(row["doc_index"], []).append((cal, len(row["sentence"].split())))
        doc_labels[row["doc_index"]] = row["label"]
    doc_labels_list = [doc_labels[k] for k in doc_groups]
    doc_scores = [doc_overall(v) for v in doc_groups.values()]
    doc_auc = auroc(doc_labels_list, doc_scores)
    print(f"\nDocument-level AUROC: {doc_auc:.4f}")
    for thr in (0.5, 0.6, 0.7, 0.85):
        tp = sum(1 for label, score in zip(doc_labels_list, doc_scores, strict=False) if label == 1 and score >= thr)
        fp = sum(1 for label, score in zip(doc_labels_list, doc_scores, strict=False) if label == 0 and score >= thr)
        print(f"  doc threshold {thr:.2f}: TPR {tp/sum(doc_labels_list):.3f}  FPR {fp/(len(doc_labels_list)-sum(doc_labels_list)):.3f}")

    domains: dict[str, dict[str, int]] = {}
    for r in rows:
        bucket = domains.setdefault(r["domain"], {"human": 0, "ai": 0})
        bucket["human" if r["label"] == 0 else "ai"] += 1

    payload = {
        "method": "platt",
        "a": round(a, 6),
        "b": round(b, 6),
        "sentence_samples": len(rows),
        "documents": len(doc_groups),
        "source": "liamdugan/raid train sample via datasets-server",
        "sentence_auroc_raw": round(raw_auc, 4),
        "sentence_auroc_calibrated": round(cal_auc, 4),
        "document_auroc_calibrated": round(doc_auc, 4),
        "domains": domains,
        "note": "Platt scaling in logit space: sigmoid(a*logit(raw_ai) + b).",
    }
    Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
