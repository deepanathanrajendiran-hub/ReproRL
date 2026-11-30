"""Metadata-only leak baseline (Section 4 of SPEC.md).

Tests whether BUG vs CLEAN can be predicted solely from surface diff statistics:
  (diff_lines, num_files, additions, deletions, add_ratio, num_hunks)

Uses 5-fold stratified cross-validation with L2-regularized logistic regression (zero extra deps)
and reports exact ROC-AUC, balanced accuracy, and per-feature summary statistics.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Tuple

FEATURE_NAMES = ("diff_lines", "num_files", "additions", "deletions", "add_ratio", "num_hunks")


def load_tasks(jsonl_path: Path) -> List[dict]:
    return [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def extract_xy(tasks: List[dict]) -> Tuple[List[List[float]], List[int]]:
    X: List[List[float]] = []
    y: List[int] = []
    for t in tasks:
        st = t["diff_stats"]
        X.append([float(st[k]) for k in FEATURE_NAMES])
        y.append(1 if t["is_buggy"] else 0)
    return X, y


def _standardize(
    X_train: List[List[float]], X_val: List[List[float]]
) -> Tuple[List[List[float]], List[List[float]]]:
    d = len(X_train[0])
    means = [sum(row[j] for row in X_train) / len(X_train) for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((row[j] - means[j]) ** 2 for row in X_train) / len(X_train)
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
    tr = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in X_train]
    va = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in X_val]
    return tr, va


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def fit_logistic_l2(
    X: List[List[float]], y: List[int], *, l2: float = 1.0, lr: float = 0.1, steps: int = 400
) -> Tuple[List[float], float]:
    n, d = len(X), len(X[0])
    w = [0.0] * d
    b = 0.0
    for _ in range(steps):
        gw = [0.0] * d
        gb = 0.0
        for row, yi in zip(X, y):
            p = _sigmoid(sum(wj * xj for wj, xj in zip(w, row)) + b)
            err = p - yi
            gb += err
            for j in range(d):
                gw[j] += err * row[j]
        for j in range(d):
            w[j] -= lr * (gw[j] / n + l2 * w[j] / n)
        b -= lr * (gb / n)
    return w, b


def predict_proba(X: List[List[float]], w: List[float], b: float) -> List[float]:
    return [_sigmoid(sum(wj * xj for wj, xj in zip(w, row)) + b) for row in X]


def compute_roc_auc(y_true: List[int], y_score: List[float]) -> float:
    """Exact ROC-AUC via Mann-Whitney U rank sum (handles ties properly)."""
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def run_leak_check(tasks: List[dict], *, k_folds: int = 5, seed: int = 42) -> Dict[str, object]:
    X, y = extract_xy(tasks)
    rng = random.Random(seed)
    pos_idx = [i for i, yi in enumerate(y) if yi == 1]
    neg_idx = [i for i, yi in enumerate(y) if yi == 0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    k = min(k_folds, len(pos_idx), len(neg_idx))
    if k < 2:
        raise ValueError(f"Need at least 2 examples per class (pos={len(pos_idx)}, neg={len(neg_idx)})")

    folds: List[List[int]] = [[] for _ in range(k)]
    for idx, i in enumerate(pos_idx):
        folds[idx % k].append(i)
    for idx, i in enumerate(neg_idx):
        folds[idx % k].append(i)

    oof_scores = [0.0] * len(y)
    for f_idx in range(k):
        val_set = set(folds[f_idx])
        tr_idx = [i for i in range(len(y)) if i not in val_set]
        va_idx = folds[f_idx]
        X_tr, X_va = _standardize([X[i] for i in tr_idx], [X[i] for i in va_idx])
        y_tr = [y[i] for i in tr_idx]
        w, b = fit_logistic_l2(X_tr, y_tr)
        preds = predict_proba(X_va, w, b)
        for i, p in zip(va_idx, preds):
            oof_scores[i] = p

    auc = compute_roc_auc(y, oof_scores)
    # Balanced accuracy at threshold = prior positive rate
    thresh = len(pos_idx) / len(y)
    tpr = sum(1 for i in pos_idx if oof_scores[i] >= thresh) / len(pos_idx)
    tnr = sum(1 for i in neg_idx if oof_scores[i] < thresh) / len(neg_idx)
    bal_acc = 0.5 * (tpr + tnr)

    # Single-feature AUCs to expose which feature (if any) leaks
    feature_aucs = {}
    for j, name in enumerate(FEATURE_NAMES):
        raw_auc = compute_roc_auc(y, [row[j] for row in X])
        feature_aucs[name] = round(max(raw_auc, 1.0 - raw_auc), 3)

    bug_lines = [t["diff_stats"]["diff_lines"] for t in tasks if t["is_buggy"]]
    clean_lines = [t["diff_stats"]["diff_lines"] for t in tasks if not t["is_buggy"]]

    return {
        "n_tasks": len(tasks),
        "n_bug": len(pos_idx),
        "n_clean": len(neg_idx),
        "k_folds": k,
        "cv_roc_auc": round(auc, 4),
        "cv_balanced_acc": round(bal_acc, 4),
        "single_feature_max_auc": feature_aucs,
        "bug_diff_lines_median": statistics.median(bug_lines),
        "clean_diff_lines_median": statistics.median(clean_lines),
        "leak_gate_pass": auc <= 0.65,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Metadata-only BUG vs CLEAN leak baseline")
    parser.add_argument("jsonl", help="Path to curated tasks JSONL")
    parser.add_argument("--max-auc", type=float, default=0.65)
    args = parser.parse_args()

    tasks = load_tasks(Path(args.jsonl))
    report = run_leak_check(tasks)
    print(json.dumps(report, indent=2))
    if report["cv_roc_auc"] > args.max_auc:
        print(f"[WARN] Metadata leak AUC={report['cv_roc_auc']} > {args.max_auc}!")
        return 1
    print(f"[PASS] Metadata leak check passed (AUC={report['cv_roc_auc']} <= {args.max_auc})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
