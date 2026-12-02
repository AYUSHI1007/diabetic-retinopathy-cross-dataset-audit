import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Set high-resolution publication font settings
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']

# Create canvas with exact publication aspect ratio (16:7)
fig, ax = plt.subplots(figsize=(16, 7), dpi=300)
ax.set_xlim(0, 16)
ax.set_ylim(0, 7)
ax.axis("off")

# Top Title Banner
ax.text(8.0, 6.75, "Fig. 1: Architectural framework of the proposed diabetic retinopathy grading, cross-domain generalization audit, and Grad-CAM interpretability pipeline",
        ha="center", va="center", fontsize=11, fontweight="bold", color="#1e293b")

# Helper function to draw stage container
def draw_stage(x, y, w, h, title, border_color, bg_color="#f8fafc"):
    rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.15",
                                  facecolor=bg_color, edgecolor=border_color, linestyle="--", linewidth=1.8, alpha=0.9)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h - 0.25, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=border_color)

# Helper function to draw inner box (tight margins, maximized font size)
def draw_box(x, y, w, h, title, lines, title_bg, text_color="#0f172a", box_bg="#ffffff", border_color=None):
    if border_color is None:
        border_color = title_bg
    # Outer box
    rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.1",
                                  facecolor=box_bg, edgecolor=border_color, linewidth=1.4)
    ax.add_patch(rect)
    
    # Title bar
    th = 0.42
    t_rect = patches.FancyBboxPatch((x, y + h - th), w, th, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=title_bg, edgecolor=title_bg, linewidth=1)
    ax.add_patch(t_rect)
    
    # Title text
    t_color = "#ffffff" if title_bg not in ["#ffffff", "#f1f5f9"] else "#0f172a"
    ax.text(x + w/2, y + h - th/2, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=t_color)
    
    # Inner body text (maximized font, tight spacing)
    n_lines = len(lines)
    if n_lines > 0:
        avail_h = h - th - 0.12
        line_step = avail_h / max(n_lines, 1)
        for i, line in enumerate(lines):
            ly = y + h - th - 0.12 - (i + 0.5) * line_step
            ax.text(x + 0.12, ly, line, ha="left", va="center", fontsize=9.2, fontweight="medium", color=text_color)

# ----------------- STAGE 1: DATA CURATION & AUDIT -----------------
draw_stage(0.2, 0.25, 3.6, 6.2, "STAGE 1: DATA CURATION & AUDIT", "#334155", "#f8fafc")

draw_box(0.35, 3.85, 3.3, 2.3, "APTOS 2019 Benchmark", [
    "• 3,662 High-Resolution Fundus Scans",
    "• Aravind Eye Hospital, India",
    "• Discrepancy Audited (3662 vs 3659)",
    "• 5 Clinical Severity Grades (0 to 4)"
], "#1e293b", text_color="#0f172a", box_bg="#ffffff")

draw_box(0.35, 2.1, 3.3, 1.55, "Stratified Leak-Free Split", [
    "• Training: 2,560 images (70%)",
    "• Validation: 549 images (15%)",
    "• Held-Out Test: 550 images (15%)"
], "#3b82f6", text_color="#0f172a", box_bg="#ffffff")

draw_box(0.35, 0.45, 3.3, 1.45, "External Cohort: IDRiD", [
    "• N = 413 Independent Patients",
    "• Differing Optical Hardware (Kowa)",
    "• Zero-Shot Generalization Stress Test"
], "#ef4444", text_color="#0f172a", box_bg="#fef2f2")

# ----------------- STAGE 2: PREPROCESSING PIPELINE -----------------
draw_stage(4.1, 0.25, 3.6, 6.2, "STAGE 2: PREPROCESSING PIPELINE", "#0284c7", "#f0f9ff")

draw_box(4.25, 4.4, 3.3, 1.75, "1. Circular Masking & Cropping", [
    "• Intensity threshold (tau = 7)",
    "• Isolate anatomical ocular globe",
    "• Strip non-informative black borders"
], "#0284c7", text_color="#0f172a", box_bg="#ffffff")

draw_box(4.25, 2.45, 3.3, 1.75, "2. Spatial Standardization", [
    "• Uniform 256 x 256 x 3 dimension",
    "• Bilinear interpolation rescaling",
    "• Aspect ratio preservation"
], "#0369a1", text_color="#0f172a", box_bg="#ffffff")

draw_box(4.25, 0.45, 3.3, 1.8, "3. Illumination Normalization", [
    "• I_norm = 4*I - 4*Gauss(sigma=10) + 128",
    "• Ben Graham local contrast balance",
    "• Removes camera temperature cast",
    "• Exposes microvascular lesions"
], "#0c4a6e", text_color="#0f172a", box_bg="#ffffff")

# ----------------- STAGE 3: EFFICIENTNET-B0 & TRAINING -----------------
draw_stage(8.0, 0.25, 3.7, 6.2, "STAGE 3: EFFICIENTNET-B0 & TRAINING", "#059669", "#f0fdf4")

draw_box(8.15, 4.4, 3.4, 1.75, "EfficientNet-B0 Backbone", [
    "• MBConv Inverted Residual Blocks",
    "• Squeeze-and-Excitation Optimization",
    "• 5.3M Parameters (ImageNet Pretrained)",
    "• Feature Vector: 1280-dim embedding"
], "#059669", text_color="#0f172a", box_bg="#ffffff")

draw_box(8.15, 2.85, 3.4, 1.35, "Classification Triage Head", [
    "• Dropout Regularization (p = 0.3)",
    "• Linear Projection: 1280 -> 5 Logits",
    "• Softmax Probabilities across Grades"
], "#047857", text_color="#0f172a", box_bg="#ffffff")

draw_box(8.15, 0.45, 3.4, 2.2, "Imbalance-Aware Loss Engine", [
    "• Class-Weighted Cross-Entropy Loss",
    "• 9.4x Penalty Weight on Grade 3 errors",
    "• AdamW Optimizer (Weight Decay = 1e-4)",
    "• Cosine Annealing Schedule (10 Epochs)",
    "• Checkpoint: Peak Validation QWK"
], "#d97706", text_color="#0f172a", box_bg="#fffbeb")

# ----------------- STAGE 4: AUDIT & EXPLAINABILITY -----------------
draw_stage(12.0, 0.25, 3.8, 6.2, "STAGE 4: DUAL-PROTOCOL AUDIT & CAM", "#7c3aed", "#faf5ff")

draw_box(12.15, 4.4, 3.5, 1.75, "Protocol-A (Source Domain)", [
    "• Held-Out APTOS Split (N = 550)",
    "• Accuracy: 83.64%  |  QWK: 0.9072",
    "• Macro-F1: 0.7277  |  MAGE: 0.211",
    "• High Expert Concordance (Near-Perfect)"
], "#16a34a", text_color="#0f172a", box_bg="#f0fdf4")

draw_box(12.15, 2.45, 3.5, 1.75, "Protocol-B (Cross-Domain Shift)", [
    "• Zero-Shot IDRiD Cohort (N = 413)",
    "• Accuracy: 32.69%  |  Collapse: -50.95%",
    "• QWK: 0.0158 (Degrades to chance level)",
    "• Severe Mode Collapse into Grade 2"
], "#dc2626", text_color="#0f172a", box_bg="#fef2f2")

draw_box(12.15, 0.45, 3.5, 1.8, "Grad-CAM Failure Taxonomy", [
    "• Final Conv Layer: Conv2d(320, 1280)",
    "• Quad A: True Positive lesion capture",
    "• Quad B: False Negative under-call hazard",
    "• Quad C: False Positive optic edge glare",
    "• Quad D: Off-by-two diffuse guessing"
], "#7c3aed", text_color="#0f172a", box_bg="#faf5ff")

# ----------------- CONNECTING ARROWS -----------------
arrow_kw = dict(arrowstyle="-|>", color="#475569", lw=2.2, mutation_scale=18)

# Stage 1 to Stage 2
ax.annotate("", xy=(4.25, 5.27), xytext=(3.65, 5.0), arrowprops=arrow_kw)

# Stage 2 to Stage 3
ax.annotate("", xy=(8.15, 5.27), xytext=(7.55, 1.35), arrowprops=arrow_kw)

# Stage 3 to Stage 4 (3 distinct arrows showing audit flow)
ax.annotate("", xy=(12.15, 5.27), xytext=(11.55, 5.27), arrowprops=arrow_kw)
ax.annotate("", xy=(12.15, 3.32), xytext=(11.55, 3.52), arrowprops=arrow_kw)
ax.annotate("", xy=(12.15, 1.35), xytext=(11.55, 1.55), arrowprops=arrow_kw)

plt.tight_layout()
out_path = "figure_1_methodology_flowchart.png"
plt.savefig(out_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Generated readable Figure 1 at: {out_path}")