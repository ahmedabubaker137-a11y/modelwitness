"""Plot saved measurements; no recomputation or manually entered metrics."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / "extended_results.json").read_text())
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
datasets = list(data["datasets"])
positions = np.arange(len(datasets))
for offset, (selector, label, color) in enumerate(
    [
        ("majority_signed_topk", "Majority selector", "#8097aa"),
        ("simple_perturbation_stability", "Stability selector", "#7d9e6f"),
        ("ere_empirical", "ERE empirical support", "#196b61"),
    ]
):
    measurements = [data["datasets"][name]["coverage_summary"][selector] for name in datasets]
    means = np.array([m["mean"] for m in measurements])
    bounds = np.array([m["interval"] for m in measurements])
    axes[0].bar(
        positions + (offset - 1) * 0.23,
        means,
        width=0.23,
        label=label,
        color=color,
        yerr=np.maximum(0, np.array([means - bounds[:, 0], bounds[:, 1] - means])),
        capsize=2,
    )
axes[0].set(
    xticks=positions,
    xticklabels=[n.replace("_", "\n") for n in datasets],
    ylim=(0, 1.08),
    ylabel="Inputs with at least one selected reason",
    title="Held-out query coverage",
)
axes[0].legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1)
axes[0].set_title("Held-out query coverage", pad=62)
rows = data["exact_support_selection"]["rows"]
for key, label, color in [
    ("majority_selection_rate", "Majority selector", "#8097aa"),
    ("empirical_threshold_selection_rate", "Empirical threshold", "#7d9e6f"),
    ("percentile_bootstrap_selection_rate", "Percentile bootstrap", "#a06b4f"),
    ("ere_verification_rate", "ERE verification", "#196b61"),
]:
    selected = [
        r for r in rows if r["true_model_support"] == 0.7 and r["true_perturbation_support"] == 1.0
    ]
    axes[1].plot(
        [r["draws_per_family"] for r in selected],
        [r[key] for r in selected],
        marker="o",
        label=label,
        color=color,
    )
axes[1].set(
    xlabel="Independent draws in each evidence family",
    ylabel="Exact selection probability",
    title="Known support violation: p=.7 < .8",
    ylim=(0, 1.05),
)
axes[1].legend(fontsize=7)
decomposition = data["crossed_retraining"]["per_feature"]
features = list(decomposition)
bottom = np.zeros(len(features))
for order, label, color in [
    (1, "Main effects", "#196b61"),
    (2, "Pair interactions", "#7d9e6f"),
    (3, "Order ≥3 interactions", "#8097aa"),
]:
    fractions = np.array(
        [
            sum(
                v
                for k, v in decomposition[name]["fractions"].items()
                if (len(k.split(":")) == order if order < 3 else len(k.split(":")) >= 3)
            )
            for name in features
        ]
    )
    axes[2].bar(features, fractions, bottom=bottom, label=label, color=color)
    bottom += fractions
axes[2].set(
    ylim=(0, 1.05),
    ylabel="Fraction of empirical grid variance",
    title="Six-factor crossed experiment",
)
axes[2].legend(fontsize=7, loc="lower right")
fig.suptitle("ModelWitness: measured evidence and operational scope", fontsize=13)
fig.supxlabel(
    f"Public-data intervals resample {len(data['profile']['seeds'])} fixed-data split blocks; no causal explanation truth is available.\nSynthetic support and complete-grid decomposition have their explicitly defined operational ground truth.",
    fontsize=8,
)
fig.savefig(ROOT / "extended-results.png", dpi=180)
print(ROOT / "extended-results.png")
