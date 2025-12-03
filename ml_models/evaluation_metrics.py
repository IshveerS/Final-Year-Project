from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
import numpy as np


def evaluate_model(y_true, y_pred):
    """Compute evaluation metrics and handle different label types.

    Works for numeric labels (0/1) and string labels (e.g. 'M'/'B').
    For binary problems it will choose the positive label as follows:
      - 'M' if present (original malignant label used in some datasets)
      - 1 if numeric labels contain 1
      - otherwise the second label in sorted order
    For non-binary problems (or if label detection fails) it falls back to
    macro-averaged precision/recall/f1.
    """
    # Normalize inputs to numpy arrays
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    # Basic accuracy always available
    acc = accuracy_score(y_true_arr, y_pred_arr)

    # Determine unique labels across true and pred
    labels = np.unique(np.concatenate([y_true_arr, y_pred_arr]))

    # Binary case
    if labels.size == 2:
        # Prefer 'M' if present (common in some BC datasets)
        if any(str(l) == 'M' for l in labels):
            pos_label = 'M'
        # If numeric and contains 1, use 1 as positive
        elif np.issubdtype(labels.dtype, np.number) and (1 in labels):
            pos_label = 1
        else:
            # default to the second label (sorted order)
            pos_label = labels[1]

        precision = precision_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0)
        recall = recall_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0)
        f1 = f1_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0)
    else:
        # Multi-class or degenerate case: use macro averages
        precision = precision_score(y_true_arr, y_pred_arr, average='macro', zero_division=0)
        recall = recall_score(y_true_arr, y_pred_arr, average='macro', zero_division=0)
        f1 = f1_score(y_true_arr, y_pred_arr, average='macro', zero_division=0)

    return {
        "Accuracy": acc,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }
