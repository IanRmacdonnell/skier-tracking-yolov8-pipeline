"""Deterministic detection evaluation for skier-tracking experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


Box = Tuple[float, float, float, float]


def iou(left: Sequence[float], right: Sequence[float]) -> float:
    lx1, ly1, lx2, ly2 = map(float, left)
    rx1, ry1, rx2, ry2 = map(float, right)
    ix1, iy1, ix2, iy2 = max(lx1, rx1), max(ly1, ry1), min(lx2, rx2), min(ly2, ry2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    left_area = max(0.0, lx2 - lx1) * max(0.0, ly2 - ly1)
    right_area = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def group_by_frame(rows: Iterable[Dict[str, object]]) -> Dict[int, List[Dict[str, object]]]:
    grouped: Dict[int, List[Dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(int(row["frame"]), []).append(row)
    return grouped


def match_frame(
    ground_truth: List[Dict[str, object]],
    predictions: List[Dict[str, object]],
    threshold: float,
) -> Tuple[int, int, int, List[float]]:
    candidates = []
    for gt_index, truth in enumerate(ground_truth):
        for pred_index, prediction in enumerate(predictions):
            score = iou(truth["box"], prediction["box"])
            if score >= threshold:
                candidates.append((score, gt_index, pred_index))
    matched_truth, matched_predictions, scores = set(), set(), []
    for score, gt_index, pred_index in sorted(candidates, reverse=True):
        if gt_index in matched_truth or pred_index in matched_predictions:
            continue
        matched_truth.add(gt_index)
        matched_predictions.add(pred_index)
        scores.append(score)
    true_positives = len(scores)
    return true_positives, len(predictions) - true_positives, len(ground_truth) - true_positives, scores


def evaluate_detections(
    ground_truth: Iterable[Dict[str, object]],
    predictions: Iterable[Dict[str, object]],
    iou_threshold: float = 0.5,
) -> Dict[str, object]:
    truth_by_frame = group_by_frame(ground_truth)
    prediction_by_frame = group_by_frame(predictions)
    frames = sorted(set(truth_by_frame) | set(prediction_by_frame))
    tp = fp = fn = 0
    matched_ious: List[float] = []
    frame_results = []
    for frame in frames:
        frame_tp, frame_fp, frame_fn, scores = match_frame(
            truth_by_frame.get(frame, []), prediction_by_frame.get(frame, []), iou_threshold
        )
        tp += frame_tp
        fp += frame_fp
        fn += frame_fn
        matched_ious.extend(scores)
        frame_results.append({"frame": frame, "true_positives": frame_tp, "false_positives": frame_fp, "false_negatives": frame_fn})
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "iou_threshold": iou_threshold,
        "frames": len(frames),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "mean_matched_iou": round(sum(matched_ious) / len(matched_ious), 6) if matched_ious else 0.0,
        "frame_results": frame_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate skier detections against labeled ground truth.")
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    args = parser.parse_args()
    truth = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    print(json.dumps(evaluate_detections(truth, predictions, args.iou_threshold), indent=2))


if __name__ == "__main__":
    main()
