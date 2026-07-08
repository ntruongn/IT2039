"""Shared diagnosis metrics (Experiments E1/E2/E3)."""

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, precision_recall_curve, roc_curve, auc, confusion_matrix,
)


def compute_diagnosis_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Compute the standard binary-diagnosis metric suite used across
    E1/E2/E3: accuracy, precision, recall, F1, ROC-AUC, confusion matrix,
    and the precision-recall curve/AUC-PR.
    """
    y_pred = [1 if p > threshold else 0 for p in y_prob]

    precision, recall, _ = precision_recall_curve(y_true, y_prob)

    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_true, y_prob),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
        'precision_recall_auc': float(auc(recall, precision)),
    }
