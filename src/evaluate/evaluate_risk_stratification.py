"""Shared risk-stratification metrics (Experiments E4/E5): 3-class
Low/Intermediate/High classification. Not yet callable end-to-end since
no E4/E5 model produces predictions yet (see src/train/train_e4_image_risk.py,
src/train/train_e5_multimodal_risk.py).
"""

from sklearn.metrics import f1_score, roc_auc_score

RISK_CLASSES = ["Low", "Intermediate", "High"]


def compute_risk_stratification_metrics(y_true, y_prob_matrix) -> dict:
    """y_true: 1D array of class indices (0=Low, 1=Intermediate, 2=High).
    y_prob_matrix: (n_samples, 3) array of per-class probabilities.
    Returns macro/weighted F1 and one-vs-rest ROC-AUC per docx E4/E5 spec.
    """
    y_pred = [int(row.argmax()) for row in y_prob_matrix]
    return {
        'f1_macro': f1_score(y_true, y_pred, average='macro'),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted'),
        'roc_auc_ovr': roc_auc_score(y_true, y_prob_matrix, multi_class='ovr'),
    }
