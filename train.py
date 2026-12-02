import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataset import RetinalDataset
from metrics import compute_all_metrics

# 1. MODEL ARCHITECTURE DEFINED DIRECTLY HERE
class RetinopathyClassifier(nn.Module):
    def __init__(self, num_classes=5, pretrained=True):
        super(RetinopathyClassifier, self).__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = efficientnet_b0(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

# 2. OUTPUT DIRECTORIES
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# 3. HYPERPARAMETERS
EPOCHS = 10
BATCH_SIZE = 32
LR = 3e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Training on device: {DEVICE}")

# 4. DATA LOADERS
train_dataset = RetinalDataset("manifests/manifest_aptos_train.csv", is_train=True)
val_dataset = RetinalDataset("manifests/manifest_aptos_val.csv", is_train=False)

# On Windows, num_workers=0 avoids multiprocessing spawn overhead
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# 5. WEIGHTED LOSS (Handle Class Imbalance from Table 1)
train_counts = [1262, 258, 699, 134, 207]
weights = 1.0 / torch.tensor(train_counts, dtype=torch.float)
weights = weights / weights.sum()
weights = weights.to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=weights)

# 6. MODEL & OPTIMIZER
model = RetinopathyClassifier(num_classes=5, pretrained=True).to(DEVICE)
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# 7. TRAINING LOOP
best_val_qwk = -1.0
history = {"train_loss": [], "val_loss": [], "val_qwk": [], "val_f1": [], "val_mage": []}

print("\n" + "=" * 65)
print("🔬 STARTING EXPERIMENT P1-E1: APTOS BASELINE TRAINING")
print("=" * 65)

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0.0

    for images, targets in tqdm(train_loader, desc=f"Epoch {epoch:2d}/{EPOCHS} [Train]"):
        images, targets = images.to(DEVICE), targets.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    scheduler.step()
    epoch_train_loss = running_loss / len(train_dataset)

    # VALIDATION
    model.eval()
    val_loss = 0.0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for images, targets in tqdm(val_loader, desc=f"Epoch {epoch:2d}/{EPOCHS} [Val]"):
            images, targets = images.to(DEVICE), targets.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, targets)
            val_loss += loss.item() * images.size(0)

            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().numpy())

    epoch_val_loss = val_loss / len(val_dataset)
    m = compute_all_metrics(all_targets, all_preds)

    history["train_loss"].append(epoch_train_loss)
    history["val_loss"].append(epoch_val_loss)
    history["val_qwk"].append(m["QWK"])
    history["val_f1"].append(m["Macro_F1"])
    history["val_mage"].append(m["MAGE"])

    print(f"Epoch {epoch:2d}/{EPOCHS} | Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val QWK: {m['QWK']:.4f} | Val F1: {m['Macro_F1']:.4f} | MAGE: {m['MAGE']:.3f}")

    # SAVE BEST CHECKPOINT BASED ON QWK (Blueprint Selection Rule)
    if m["QWK"] > best_val_qwk:
        best_val_qwk = m["QWK"]
        torch.save(model.state_dict(), os.path.join(RESULTS_DIR, "best_model.pth"))
        print(f"⭐ New Best Model Saved! (QWK: {best_val_qwk:.4f})")

# 8. SAVE TRAINING LOGS
df_history = pd.DataFrame(history)
df_history.to_csv(os.path.join(RESULTS_DIR, "training_history.csv"), index=False)

# 9. GENERATE FIGURE 2 (Blueprint Deliverable)
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# Plot Losses
ax1.plot(range(1, EPOCHS + 1), history["train_loss"], label="Train Loss", color="#2980b9", lw=2.5)
ax1.plot(range(1, EPOCHS + 1), history["val_loss"], label="Val Loss", color="#e74c3c", lw=2.5)
ax1.set_title("Training vs. Validation Loss", fontsize=13, weight="bold")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Weighted Cross-Entropy Loss")
ax1.legend()

# Plot QWK and Macro-F1
ax2.plot(range(1, EPOCHS + 1), history["val_qwk"], label="Val QWK", color="#27ae60", lw=2.5)
ax2.plot(range(1, EPOCHS + 1), history["val_f1"], label="Val Macro-F1", color="#f39c12", lw=2.5)
ax2.set_title("Validation Clinical Metrics (QWK & Macro-F1)", fontsize=13, weight="bold")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Score")
ax2.legend()

plt.tight_layout()
fig2_path = os.path.join(RESULTS_DIR, "figure_2_learning_curves.png")
plt.savefig(fig2_path, dpi=300)
print(f"\n📊 DELIVERABLE: Saved Figure 2 learning curves to '{fig2_path}'!")
print(f"🏆 Best Validation QWK: {best_val_qwk:.4f}")