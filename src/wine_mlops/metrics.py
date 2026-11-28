"""Métriques communes aux évaluations de classification Wine."""

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .common import CLASSES


def classification_metrics(y_true, y_pred):
    """Calcule les scores et la matrice dans l’ordre de classes du TP."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=CLASSES).tolist(),
    }
