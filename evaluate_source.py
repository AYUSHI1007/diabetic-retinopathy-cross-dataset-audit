import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b0
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm

from dataset import RetinalDataset
from metrics import compute_all_metrics

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# 1. LOAD MODEL ARCHITECTURE
class RetinopathyClassifier(nn.Module):
    def __init__(self, num_classes=5):
        super(RetinopathyClassifier, self).__init__()
        self.backbone = efficientnet_b0(weights=None)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Running evaluation on: {DEVICE}")

# 2. LOAD TRAINED CHECKPOINT
model_path = os.path.join(RESULTS_DIR, "best_model.pth")
if not os.path.exists(model_path):
    print(f"❌ Could not find {model_path}!")
    exit()

model = RetinopathyClassifier(num_classes=5).to(DEVICE)
model.load_state_dict(torch.load(model_path, map_location=DEVICE))
model.eval()
print(f"✅ Loaded trained weights from '{model_path}' successfully!")

# 3. LOAD SOURCE TEST SET (550 HELD-OUT IMAGES)
test_dataset = RetinalDataset("manifests/manifest_aptos_test.csv", is_train=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
print(f"📷 Evaluating on {len(test_dataset)} held-out source test images...")

# 4. RUN INFERENCE
all_preds, all_targets = [], []
with torch.no_grad():
    for images, targets in tqdm(test_loader, desc="Evaluating Source Test"):
        images = images.to(DEVICE)
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(targets.numpy())

all_targets = np.array(all_targets)
all_preds = np.array(all_preds)

# 5. COMPUTE CLINICAL METRICS (Blueprint Deliverables)
metrics = compute_all_metrics(all_targets, all_preds)

print("\n" + "=" * 65)
print("🔬 EXPERIMENT P1-E2: HELD-OUT SOURCE (APTOS) TEST RESULTS")
print("=" * 65)
print(f"Accuracy:                {metrics['Accuracy'] * 100:.2f}%")
print(f"Quadratic Weighted Kappa (QWK): {metrics['QWK']:.4f}")
print(f"Macro-F1 Score:          {metrics['Macro_F1']:.4f}")
print(f"Mean Absolute Grade Error (MAGE): {metrics['MAGE']:.3f} grades")
print("=" * 65 + "\n")

# 6. TABLE 4: PER-CLASS PERFORMANCE
class_names = ["0: No DR", "1: Mild", "2: Moderate", "3: Severe", "4: Proliferative"]
report_dict = classification_report(all_targets, all_preds, target_names=class_names, output_dict=True, zero_division=0)
report_df = pd.DataFrame(report_dict).transpose().round(3)

print("📊 DELIVERABLE: Table 4 (Source Segment) - Class-Wise Performance")
print(report_df.to_string())
report_df.to_csv(os.path.join(RESULTS_DIR, "table_4_source_classwise.csv"))

# 7. FIGURE 3: CONFUSION MATRIX (Blueprint Deliverable)
cm = confusion_matrix(all_targets, all_preds, labels=[0, 1, 2, 3, 4])
plt.figure(figsize=(7, 6), facecolor="white")
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["No DR (0)", "Mild (1)", "Mod (2)", "Sev (3)", "Prolif (4)"],
            yticklabels=["No DR (0)", "Mild (1)", "Mod (2)", "Sev (3)", "Prolif (4)"])
plt.title("Source Domain (APTOS Held-Out) Confusion Matrix", fontsize=12, weight="bold", pad=12)
plt.xlabel("Predicted DR Grade", fontsize=11, weight="bold")
plt.ylabel("Ground Truth DR Grade", fontsize=11, weight="bold")
plt.tight_layout()

fig3_path = os.path.join(RESULTS_DIR, "figure_3_source_confusion_matrix.png")
plt.savefig(fig3_path, dpi=300)
print(f"\n📊 DELIVERABLE: Saved Figure 3 Confusion Matrix to '{fig3_path}'!")