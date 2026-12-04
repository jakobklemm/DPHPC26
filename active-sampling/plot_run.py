#!/usr/bin/env python3
"""Plot accuracy, tokens/s, and best TPS over all steps of an active sampling run."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def to_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Path to an active-* run directory")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output image path (default: <run_dir>/summary_plot.png)",
    )
    parser.add_argument("--show", action="store_true", help="Display the plot window")
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    sampling_rows = read_csv(run_dir / "evaluation.sampling.csv")
    quality_rows = read_csv(run_dir / "evaluation.quality.csv")

    session = {}
    session_path = run_dir / "session.json"
    if session_path.exists():
        session = json.loads(session_path.read_text())

    # Sampling data (all 25 steps)
    sample_steps = [int(r["step"]) for r in sampling_rows]
    sampled_tps = [to_float(r["attempted_measured_performance"]) for r in sampling_rows]
    best_sampled_tps = [to_float(r["best_observed_performance"]) for r in sampling_rows]
    unit = sampling_rows[0].get("performance_unit") or "tokens/s"

    # Quality / prediction data (post-startup steps)
    qual_steps = [int(r["step"]) for r in quality_rows]
    pred_tps = [to_float(r["recommended_predicted_performance"]) for r in quality_rows]
    rec_measured_tps = [to_float(r["recommended_measured_performance"]) for r in quality_rows]

    # Cumulative best TPS across both sampled and recommended builds
    rec_by_step = dict(zip(qual_steps, rec_measured_tps))
    best_overall_tps = []
    running_best = None
    for step, s_best in zip(sample_steps, best_sampled_tps):
        candidates = [v for v in (running_best, s_best, rec_by_step.get(step)) if v is not None]
        running_best = max(candidates) if candidates else None
        best_overall_tps.append(running_best)

    # Prediction accuracy (%) = 100 * (1 - |predicted - measured| / measured)
    accuracy_pct = []
    for pred, meas in zip(pred_tps, rec_measured_tps):
        if pred is not None and meas is not None and meas > 0:
            accuracy_pct.append(100.0 * (1.0 - abs(pred - meas) / meas))
        else:
            accuracy_pct.append(None)

    fig, (ax_tps, ax_acc) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]}
    )

    # Top panel: TPS & Best TPS
    ax_tps.plot(sample_steps, sampled_tps, "o-", label="Sampled TPS", color="#1f77b4", alpha=0.85)
    ax_tps.plot(qual_steps, rec_measured_tps, "s--", label="Recommended Measured TPS", color="#ff7f0e", alpha=0.85)
    ax_tps.plot(qual_steps, pred_tps, "^:", label="Recommended Predicted TPS", color="#9467bd", alpha=0.8)
    ax_tps.plot(sample_steps, best_sampled_tps, "-", linewidth=2.2, label="Best Sampled TPS", color="#2ca02c")
    ax_tps.plot(sample_steps, best_overall_tps, "--", linewidth=2.0, label="Best Overall TPS", color="#d62728")

    ax_tps.set_ylabel(f"Performance ({unit})")
    title = f"Active Sampling Run: {run_dir.name}"
    if session.get("model") or session.get("pretrained"):
        title += f"  ({session.get('model', '')}, pretrained={session.get('pretrained', '')})"
    ax_tps.set_title(title)
    ax_tps.grid(True, linestyle="--", alpha=0.4)
    ax_tps.legend(loc="best", fontsize=9, ncol=2)

    # Bottom panel: Prediction Accuracy
    ax_acc.plot(qual_steps, accuracy_pct, "o-", color="#17becf", linewidth=2, label="Prediction Accuracy")
    ax_acc.axhline(100.0, color="gray", linestyle=":", linewidth=1)
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_xlabel("Step")
    ax_acc.set_xticks(sample_steps)
    ax_acc.set_ylim(min([a for a in accuracy_pct if a is not None], default=0) - 5, 103)
    ax_acc.grid(True, linestyle="--", alpha=0.4)
    ax_acc.legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    output_path = args.output or (run_dir / "summary_plot.png")
    fig.savefig(output_path, dpi=150)
    print(f"Saved plot to {output_path}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
