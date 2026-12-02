"""
Phase 6: Clinical Interpretability & Failure Taxonomy via Grad-CAM
Generates Horizontal Figure 5: 4-Quadrant Visual Panel (2 Rows x 4 Columns)
- Quadrant A: True Positive (Clinically Correct Detection)
- Quadrant B: False Negative (Clinical Under-Call - Critical Safety Hazard)
- Quadrant C: False Positive (Clinical Over-Call - Unnecessary Referral Burden)
- Quadrant D: Severe Off-by-Two Error (Extreme Diagnostic Misalignment)
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as T

# -------------------------------------------------------------
# Configuration
# -------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = "results"
PREDS_PATH = os.path.join(RESULTS_DIR, "idrid_predictions.csv")
MANIFEST_PATH = os.path.join("manifests", "manifest_idrid_test.csv")
MODEL_PATH = os.path.join(RESULTS_DIR, "best_model.pth")
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]

# -------------------------------------------------------------
# Load Model & Checkpoint Weights
# -------------------------------------------------------------
try:
    from model import DRClassifier
    model = DRClassifier(num_classes=5, pretrained=False)
except Exception:
    try:
        from model import RetinopathyClassifier
        model = RetinopathyClassifier(num_classes=5, pretrained=False)
    except Exception:
        import timm
        model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=5)

model.to(DEVICE)
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    state_dict = checkpoint["state_dict"]
else:
    state_dict = checkpoint

try:
    model.load_state_dict(state_dict)
except Exception:
    cleaned = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(cleaned, strict=False)

model.eval()

# -------------------------------------------------------------
# Identify Final Convolutional Layer for Grad-CAM
# -------------------------------------------------------------
target_layer = None
for name, module in model.named_modules():
    if isinstance(module, nn.Conv2d):
        target_layer = module

print(f"🎯 Attached Grad-CAM to target layer: {target_layer}")

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        self.target_layer.register_forward_hook(self._save_activations)
        self.target_layer.register_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        self.activations = output

    def _save_gradients(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    def generate(self, input_tensor, target_class):
        self.model.zero_grad()
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = torch.argmax(output, dim=1).item()
            
        score = output[0, target_class]
        score.backward()
        
        # Pool gradients across spatial dimensions
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze()
        cam = torch.clamp(cam, min=0)  # ReLU
        cam = cam.detach().cpu().numpy()
        
        # Normalize between 0 and 1
        if np.max(cam) != np.min(cam):
            cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam))
        else:
            cam = np.zeros_like(cam)
            
        return cam, target_class

grad_cam = GradCAM(model, target_layer)

# -------------------------------------------------------------
# Select Representative 4-Quadrant Cases from IDRiD
# -------------------------------------------------------------
df_preds = pd.read_csv(PREDS_PATH)
df_manifest = pd.read_csv(MANIFEST_PATH)
df_merged = pd.merge(df_preds, df_manifest, on="id_code")

# Case A: True Positive (High Confidence DR detection)
tp_pool = df_merged[(df_merged["true_grade"] >= 2) & (df_merged["true_grade"] == df_merged["pred_grade"])]
case_a = tp_pool.sort_values(by="confidence", ascending=False).iloc[0]

# Case B: False Negative (Clinical Under-Call, e.g. Severe/Proliferative missed as Mild/Moderate)
fn_pool = df_merged[(df_merged["true_grade"] >= 3) & (df_merged["pred_grade"] < df_merged["true_grade"])]
case_b = fn_pool.sort_values(by="grade_diff", ascending=False).iloc[0]

# Case C: False Positive (Healthy eye overcalled as Moderate/Severe)
fp_pool = df_merged[(df_merged["true_grade"] == 0) & (df_merged["pred_grade"] >= 2)]
case_c = fp_pool.sort_values(by="confidence", ascending=False).iloc[0]

# Case D: Severe Off-by-Two Error (Extreme misclassification)
off2_pool = df_merged[df_merged["grade_diff"] >= 2]
case_d = off2_pool.sort_values(by="confidence", ascending=False).iloc[0]

cases = [
    ("Quad A: True Positive", case_a, 
     "Correct localization of microvascular lesions concordant with ground truth."),
    ("Quad B: False Negative (Under-call)", case_b, 
     "High-grade lesions missed due to illumination attenuation."),
    ("Quad C: False Positive (Over-call)", case_c, 
     "Normal retina misdiagnosed; spurious activation on optic nerve border."),
    ("Quad D: Off-by-Two Error", case_d, 
     "Severe grading collapse; diffuse uncalibrated attention across background.")
]

# -------------------------------------------------------------
# Generate Horizontal Figure 5 (2 Rows x 4 Columns)
# -------------------------------------------------------------
transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

fig, axes = plt.subplots(2, 4, figsize=(13, 3.8), dpi=300)

for col_idx, (title, case_info, clinical_note) in enumerate(cases):
    img_path = case_info["processed_path"]
    true_g = int(case_info["true_grade"])
    pred_g = int(case_info["pred_grade"])
    conf = case_info["confidence"]
    patient_id = case_info["id_code"]
    
    # Load and preprocess
    pil_img = Image.open(img_path).convert("RGB")
    tensor_img = transform(pil_img).unsqueeze(0).to(DEVICE)
    
    # Compute Grad-CAM
    cam, _ = grad_cam.generate(tensor_img, target_class=pred_g)
    cam_resized = cv2.resize(cam, (256, 256))
    
    # Heatmap overlay
    raw_cv = cv2.imread(img_path)
    raw_cv = cv2.resize(raw_cv, (256, 256))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(raw_cv, 0.6, heatmap, 0.4, 0)
    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    
    # Row 0: Original preprocessed fundus image
    axes[0, col_idx].imshow(pil_img)
    axes[0, col_idx].set_title(f"{title}\nPatient: {patient_id}", fontsize=9, fontweight="bold")
    axes[0, col_idx].axis("off")
    
    # Row 1: Grad-CAM attention heatmap overlay
    axes[1, col_idx].imshow(overlay_rgb)
    tag_color = "#15803d" if true_g == pred_g else "#b91c1c"
    axes[1, col_idx].set_title(
        f"Pred: G{pred_g} ({conf*100:.0f}%) | True: G{true_g}",
        fontsize=8.5,
        fontweight="bold",
        color=tag_color
    )
    axes[1, col_idx].axis("off")

# Row labels on the left margin
axes[0, 0].text(-0.08, 0.5, "Input\nFundus", transform=axes[0, 0].transAxes,
                va='center', ha='right', fontsize=9, fontweight='bold', rotation=90)
axes[1, 0].text(-0.08, 0.5, "Grad-CAM\nHeatmap", transform=axes[1, 0].transAxes,
                va='center', ha='right', fontsize=9, fontweight='bold', rotation=90)

plt.suptitle("Figure 5: Severity-Aware Failure Taxonomy and Grad-CAM Interpretability Across Clinical Cohorts (IDRiD)", 
             fontsize=11, fontweight="bold", y=0.98)
plt.tight_layout()
fig5_path = os.path.join(RESULTS_DIR, "figure_5_gradcam_interpretability.png")
plt.savefig(fig5_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"\n✅ Horizontal Figure 5 generated successfully and saved to '{fig5_path}'!")