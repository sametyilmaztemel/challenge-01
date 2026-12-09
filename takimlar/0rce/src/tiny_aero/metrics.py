"""Classification metrics in pure numpy (no sklearn dependency on the board)."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if not (0 <= t < n_classes and 0 <= p < n_classes):
            raise ValueError(f"label out of range: true={t} pred={p}")
        cm[t, p] += 1
    return cm


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def classification_report(y_true: Sequence[int], y_pred: Sequence[int], class_names: List[str],
                          normal_index: int = 0) -> Dict[str, object]:
    n = len(class_names)
    cm = confusion_matrix(y_true, y_pred, n)
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)
    precision = _safe_div(tp, predicted)
    recall = _safe_div(tp, support)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    present = (support > 0) | (predicted > 0)  # same label set as sklearn: union of true and predicted
    total = cm.sum()
    # Binary view: normal vs any anomaly class.
    yt = np.asarray(y_true) != normal_index
    yp = np.asarray(y_pred) != normal_index
    a_tp = float(np.sum(yt & yp))
    a_fp = float(np.sum(~yt & yp))
    a_fn = float(np.sum(yt & ~yp))
    a_tn = float(np.sum(~yt & ~yp))
    out: Dict[str, object] = {
        "n": int(total),
        "accuracy": float(tp.sum() / total) if total else 0.0,
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "macro_precision": float(precision[present].mean()) if present.any() else 0.0,
        "macro_recall": float(recall[present].mean()) if present.any() else 0.0,
        # sklearn balanced_accuracy averages recall over classes present in y_true only
        "balanced_accuracy": float(recall[support > 0].mean()) if (support > 0).any() else 0.0,
        "weighted_f1": float((f1 * support).sum() / support.sum()) if support.sum() else 0.0,
        "anomaly_precision": a_tp / (a_tp + a_fp) if (a_tp + a_fp) else 0.0,
        "anomaly_recall": a_tp / (a_tp + a_fn) if (a_tp + a_fn) else 0.0,
        "false_positive_rate": a_fp / (a_fp + a_tn) if (a_fp + a_tn) else 0.0,
        "false_negative_rate": a_fn / (a_fn + a_tp) if (a_fn + a_tp) else 0.0,
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                   "support": int(support[i])}
            for i, name in enumerate(class_names)
        },
        "confusion_matrix": cm.tolist(),
    }
    return out


def latency_summary(latencies_ns: Sequence[int]) -> Dict[str, float]:
    if not len(latencies_ns):
        return {}
    ms = np.asarray(latencies_ns, dtype=np.float64) / 1e6
    return {
        "mean_ms": float(ms.mean()),
        "median_ms": float(np.median(ms)),
        "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)),
        "max_ms": float(ms.max()),
        "throughput_per_s": float(1000.0 / ms.mean()) if ms.mean() > 0 else 0.0,
    }
