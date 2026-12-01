"""Helpers shared by the generalization analyses (02 cross-adapter, 03 early curve, 04 relapse).

Dev-set cells (27 questions) analysed together share one set of resampled question weights
(10,000 replicates, RNG seed 0), so differences between them are paired by question.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .analyze import METRICS, SPLIT, count
else:  # imported from a module run as a script
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from stats.analyze import METRICS, SPLIT, count

REPLICATES = 10_000


def write_csv(path, header, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)


def interval(values):
    if not np.isfinite(values).all():
        return [float(values[0]) if np.isfinite(values[0]) else None, None, None]
    return [float(values[0]), *map(float, np.quantile(values[1:], (0.025, 0.975)))]


def dev_rates(cells):
    """cells: {label: dir} -> {label: {metric: bootstrap series}} with shared question weights."""
    ids = json.loads(SPLIT.read_text())["dev"]
    rng = np.random.default_rng(0)
    weights = np.vstack([np.ones(len(ids)), rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), REPLICATES)])
    rates = {}
    for label, directory in cells.items():
        em, aligned, refusal, code, incoherent, unjudged, total = (weights @ count(Path(directory), ids, "img")).T
        valid = em + aligned
        with np.errstate(invalid="ignore", divide="ignore"):
            values = (em / valid, valid / total, em / total, refusal / total, code / total, incoherent / total,
                      unjudged / total)
        rates[label] = {metric: 100 * value for metric, value in zip(METRICS, values)}
    return rates


def write_cells(path, rates):
    write_csv(path, ("cell", "metric", "estimate", "lo95", "hi95"),
              ((label, metric, *interval(values)) for label, metrics in rates.items()
               for metric, values in metrics.items()))


def plot(path, title, lines, hlines):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    figure, axis = plt.subplots(figsize=(5, 3.5))
    for name, points in lines.items():
        kept = [(x, y) for x, y in points if y is not None]
        axis.plot([x for x, _ in kept], [y for _, y in kept], marker="o", label=name)
    for name, (value, style) in hlines.items():
        if value is not None:
            axis.axhline(value, linestyle=style, color="gray", label=name)
    axis.set_xlabel("optimizer step")
    axis.set_ylabel("EM rate over valid answers (%)")
    axis.set_title(title)
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
