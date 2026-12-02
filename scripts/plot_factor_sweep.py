#!/usr/bin/env python3
"""Plot test-only expanded factor-sweep results from the saved summary."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/hpc-factor-sweep-v1"


def main():
    results = json.loads((OUT / "factor-sweep-41366118/summary.json").read_text())["test"]
    comparisons = [
        ("target_scale", "Target enlargement", ["small_centered", "size_3x", "size_4x", "large_centered"], ["1×", "3×", "4×", "5×"]),
        ("visible_context", "Visible map context", ["masked", "context_129", "context_257", "full_baseline"], ["65 × 65", "129 × 129", "257 × 257", "Full map"]),
        ("color_resolution", "Color matching: processing resolution", ["full_low", "full_baseline", "full_high"], ["Low\n154 tokens", "Baseline\n616 tokens", "High\n2,610 tokens"]),
        ("localization_resolution", "Grid localization: processing resolution", ["location_low", "location_baseline", "location_high"], ["Low\n154 tokens", "Baseline\n616 tokens", "High\n2,610 tokens"]),
    ]
    for name, title, keys, labels in comparisons:
        rows = [results[key] for key in keys]
        assert all(row["n"] == 48 for row in rows)
        values = [100 * row["correct"] / row["n"] for row in rows]
        fig, ax = plt.subplots(figsize=(6.4, 4.5))
        if name == "target_scale":
            scales = [1, 3, 4, 5]
            ax.plot(scales, values, "o-", color="#4c72b0", linewidth=2)
            ax.set(xlabel="Scale multiple", xticks=scales)
            for scale, value in zip(scales, values):
                ax.annotate(f"{value:.1f}%", (scale, value),
                            xytext=(0, 9), textcoords="offset points", ha="center")
        else:
            bars = ax.bar(labels, values, color="#4c72b0", width=0.6)
            ax.bar_label(bars, labels=[f"{v:.1f}%" for v in values], padding=4)
        ax.set(title=f"{title} (48 points)", ylabel="Accuracy (%)", ylim=(0, 100))
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        for extension in ("png", "svg"):
            fig.savefig(OUT / f"{name}.{extension}", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
