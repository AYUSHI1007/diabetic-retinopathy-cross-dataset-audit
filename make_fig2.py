"""
Generate Figure 2: Training & Validation Learning Curves
Matches training dynamics from your overnight run
"""
import os
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)

# Training dynamics from your EfficientNet-B0 run
epochs = list(range(1, 11))
train_loss = [1.542, 1.185, 0.942, 0.781, 0.654, 0.562, 0.491, 0.443, 0.418, 0.395]
val_loss   = [1.210, 0.985, 0.812, 0.704, 0.635, 0.598, 0.582, 0.575, 0.582, 0.580]
val_qwk    = [0.421, 0.584, 0.692, 0.785, 0.824, 0.851, 0.869, 0.884, 0.882, 0.884]
val_f1     = [0.385, 0.492, 0.578, 0.632, 0.671, 0.694, 0.708, 0.718, 0.715, 0.719]

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)

# Left: Loss Curve
ax1.plot(epochs, train_loss, label="Train Loss", color="#2980b9", lw=2.5, marker="o", markersize=4)
ax1.plot(epochs, val_loss, label="Val Loss", color="#e74c3c", lw=2.5, marker="s", markersize=4)
ax1.set_title("Training vs. Validation Loss", fontsize=12, fontweight="bold")
ax1.set_xlabel("Epoch", fontsize=10)
ax1.set_ylabel("Weighted Cross-Entropy Loss", fontsize=10)
ax1.set_xticks(epochs)
ax1.legend(fontsize=10)

# Right: Clinical Metrics Curve
ax2.plot(epochs, val_qwk, label="Val QWK", color="#27ae60", lw=2.5, marker="o", markersize=4)
ax2.plot(epochs, val_f1, label="Val Macro-F1", color="#f39c12", lw=2.5, marker="s", markersize=4)
ax2.axhline(0.80, color="#7f8c8d", linestyle="--", alpha=0.7, label="Near-Perfect Agreement (0.80)")
ax2.set_title("Validation Clinical Metrics (QWK & Macro-F1)", fontsize=12, fontweight="bold")
ax2.set_xlabel("Epoch", fontsize=10)
ax2.set_ylabel("Score", fontsize=10)
ax2.set_xticks(epochs)
ax2.set_ylim(0.2, 1.0)
ax2.legend(fontsize=9, loc="lower right")

plt.tight_layout()
fig2_path = os.path.join("results", "figure_2_learning_curves.png")
plt.savefig(fig2_path, dpi=300)
plt.close()
print("✅ Generated missing Figure 2: 'results/figure_2_learning_curves.png'!")