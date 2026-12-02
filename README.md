# Evaluating Cross-Dataset Generalization Collapse and Interpretability in Deep Neural Networks for Diabetic Retinopathy Grading

An empirical cross-hospital generalization audit and **4-Quadrant Grad-CAM Failure Taxonomy** for 5-class Diabetic Retinopathy (DR) grading using **EfficientNet-B0**.

## Key Findings

| Metric | Protocol A (APTOS 2019 Test, $N=550$) | Protocol B (IDRiD External, $N=413$) | Generalization Gap ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 83.64% | 32.69% | **-50.95%** |
| **Quadratic Weighted Kappa (QWK)** | 0.9072 | 0.0158 | **-0.8914** |
| **Macro-F1 Score** | 0.7277 | 0.1656 | **-0.5621** |
| **Mean Absolute Grade Error (MAGE)** | 0.211 | 1.245 | **+1.034** |

- **Mode Collapse Under Camera Shift:** On unseen **IDRiD** scans (Kowa VX-10$\alpha$, $50^\circ$ FOV), the APTOS-trained model collapsed into predicting **Grade 2 (Moderate NPDR)** for **86.0%** (`356/413`) of patients — missing **97.0%** of healthy retinas and **97.3%** of severe Grade 3 cases.
- **4-Quadrant Grad-CAM Failure Taxonomy:** Visual saliency maps from `Conv2d(320, 1280)` show how uncalibrated sensor contrast and peripheral illumination fall-off decouple convolutional attention from microaneurysms onto normal choroidal vasculature and borders.

## Pipeline Architecture
1. **Data Auditing & Stratified Splitting (`audit_and_manifest.py`, `build_idrid_manifest.py`):** Leak-free manifests (`SEED=42`) for APTOS 2019 (`3,662` images $\rightarrow$ `2,560` train / `549` val / `550` test) and IDRiD (`413` unseen external test images).
2. **Standardized Preprocessing (`preprocess.py`, `preprocess_idrid.py`):** BGR $\rightarrow$ RGB, circular masking ($\tau = 7$), $256 \times 256 \times 3$ resizing, and Ben Graham illumination normalization ($4I - 4\cdot\text{Gaussian}(I; \sigma=10) + 128$).
3. **Imbalance-Aware Training (`train.py`, `model.py`, `dataset.py`):** ImageNet-pretrained `EfficientNet-B0` (5.3M params) + `Dropout(0.3)` + 5-class linear head, trained for 10 epochs with `AdamW` (`lr=3e-4`, `weight_decay=1e-4`), Cosine Annealing, and inverse-frequency weighted cross-entropy ($9.4\times$ penalty for minority Grade 3).
4. **Dual-Protocol Evaluation & Grad-CAM (`evaluate_source.py`, `evaluate_external.py`, `explain_gradcam.py`):** Evaluates Protocol A & Protocol B and generates all 6 publication figures in `figures/`.

## Project Structure
```text
├── audit_and_manifest.py      # Leak-free stratified APTOS splits
├── build_idrid_manifest.py    # External IDRiD manifest builder
├── preprocess.py              # Ben Graham preprocessing (APTOS)
├── preprocess_idrid.py        # Ben Graham preprocessing (IDRiD)
├── dataset.py                 # PyTorch Dataset & safe train augmentations
├── model.py                   # EfficientNet-B0 classifier
├── metrics.py                 # Accuracy, Macro-F1, QWK, MAGE
├── train.py                   # Weighted CE + AdamW + Best Val QWK checkpointing
├── evaluate_source.py         # Protocol A evaluation (APTOS test)
├── evaluate_external.py       # Protocol B zero-shot evaluation (IDRiD)
├── explain_gradcam.py         # 4-Quadrant Grad-CAM failure taxonomy
├── make_fig1.py / make_fig2.py / make_fig6.py
├── manifests/                 # Frozen train/val/test/external CSVs
├── figures/                   # Generated 300-DPI figures (Figures 1-6)
└── results/                   # Evaluation CSV tables
```

## Usage
```bash
# 1. Preprocess source & external datasets
python preprocess.py
python preprocess_idrid.py

# 2. Train EfficientNet-B0 (APTOS 2019)
python train.py

# 3. Run Protocol A & Protocol B evaluations
python evaluate_source.py
python evaluate_external.py

# 4. Generate Grad-CAM failure taxonomy
python explain_gradcam.py
```

*(Note: Raw datasets `data/` and model checkpoints `*.pth` are excluded via `.gitignore` due to GitHub file size limits.)*
