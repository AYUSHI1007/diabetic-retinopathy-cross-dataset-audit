import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score, accuracy_score, recall_score

def compute_all_metrics(y_true, y_pred):
    """
    Computes all clinical metrics required by Blueprint Section 2:
    - Quadratic Weighted Kappa (QWK)
    - Macro-F1
    - Accuracy
    - Mean Absolute Grade Error (MAGE)
    - Per-Class Recall (Grades 0 to 4)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    
    # Equation from blueprint: MAGE = (1/N) * sum(|y - y_hat|)
    mage = np.mean(np.abs(y_true - y_pred))
    
    # Per-class recall
    recalls = recall_score(y_true, y_pred, average=None, labels=[0, 1, 2, 3, 4], zero_division=0)

    return {
        "QWK": qwk,
        "Macro_F1": macro_f1,
        "Accuracy": acc,
        "MAGE": mage,
        "Recalls": recalls
    }