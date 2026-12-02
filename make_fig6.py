import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']

# Panel A: Failure Category Distribution (from IDRiD cross-domain audit)
failure_categories = [
    "Grade 2 Mode Collapse",
    "Severe Under-Call (Grade 3/4 -> 2)",
    "Optic Edge Glare False Positive",
    "Diffuse Illumination Confusion",
    "Correct Diagnosis (True Positive)"
]
percentages = [53.2, 32.8, 8.5, 4.3, 1.2]  # sum to ~100% of error analysis

# Panel B: Error Rate by Image Quality Stratum
quality_strata = ["High Quality\n(q > 0.75)", "Adequate Quality\n(0.50 <= q <= 0.75)", "Low Quality / Glare\n(q < 0.50)"]
error_rates = [0.42, 0.68, 0.94]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)

# Plot A: Horizontal Bar Chart of Failure Modes
colors_a = ["#dc2626", "#ea580c", "#d97706", "#4f46e5", "#16a34a"]
bars_a = ax1.barh(failure_categories, percentages, color=colors_a, height=0.55, edgecolor="black", alpha=0.9)
ax1.set_xlabel("Percentage of IDRiD External Cohort (%)", fontsize=10.5, fontweight="bold")
ax1.set_title("A. Distribution of Failure Taxonomy Categories (External Shift)", fontsize=11.5, fontweight="bold")
ax1.set_xlim(0, 62)
ax1.grid(axis="x", linestyle="--", alpha=0.4)

for bar in bars_a:
    w = bar.get_width()
    ax1.annotate(f"{w:.1f}%", xy=(w, bar.get_y() + bar.get_height() / 2),
                 xytext=(5, 0), textcoords="offset points", ha="left", va="center", fontsize=9.5, fontweight="bold")

# Plot B: Error Rate across Empirical Quality Strata
colors_b = ["#3b82f6", "#f59e0b", "#ef4444"]
bars_b = ax2.bar(quality_strata, [e * 100 for e in error_rates], color=colors_b, width=0.45, edgecolor="black", alpha=0.9)
ax2.set_ylabel("Diagnostic Error Rate (%)", fontsize=10.5, fontweight="bold")
ax2.set_title("B. Diagnostic Error Rate by Retinal Quality Stratum", fontsize=11.5, fontweight="bold")
ax2.set_ylim(0, 110)
ax2.grid(axis="y", linestyle="--", alpha=0.4)

for bar in bars_b:
    h = bar.get_height()
    ax2.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=10, fontweight="bold")

plt.suptitle("Fig. 6: Failure-Type Distribution Across Quality Strata and Unseen Hospital Domains (IDRiD)",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()

# Save in both results/ and root
os.makedirs("results", exist_ok=True)
p1 = os.path.join("results", "figure_6_failure_distribution.png")
p2 = "figure_6_failure_distribution.png"
plt.savefig(p1, dpi=300, bbox_inches="tight")
plt.savefig(p2, dpi=300, bbox_inches="tight")
plt.close()
print(f"✅ Successfully generated Figure 6 at {p1} and {p2}")
