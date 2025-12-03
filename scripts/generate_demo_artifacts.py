"""Generate demo artifacts: comparison chart and per-algorithm ROC/confusion matrix PNGs (headless).

This script runs the training pipeline for each algorithm and saves charts under `reports/demo/`.
"""
import os, sys
# ensure project root is on sys.path when running the script directly
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ml_models.model_trainer import train_model
from ml_models.evaluation_metrics import evaluate_model
from sklearn.metrics import confusion_matrix, roc_curve, auc
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

ALGORITHMS = ["Random Forest", "Support Vector Machine", "Logistic Regression", "K-Nearest Neighbors"]

os.makedirs('reports/demo', exist_ok=True)

print('Loading dataset...')
df = pd.read_csv('assets/dataset.csv')

metrics_by_algo = {}
roc_data = {}

for algo in ALGORITHMS:
    print('Training', algo)
    model, X_test, y_test, y_pred, y_score, report = train_model(df, algo)
    metrics = evaluate_model(y_test, y_pred)
    try:
        if y_score is not None:
            fpr, tpr, _ = roc_curve(y_test, y_score)
            roc_auc = auc(fpr, tpr)
        else:
            fpr, tpr, roc_auc = None, None, None
    except Exception:
        fpr, tpr, roc_auc = None, None, None

    metrics['AUC'] = roc_auc if roc_auc is not None else 0.0
    metrics_by_algo[algo] = metrics
    roc_data[algo] = (fpr, tpr, roc_auc)

    # save confusion
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4,3))
    plt.imshow(cm, cmap='Blues')
    plt.title(f'{algo} Confusion')
    for (i, j), val in np.ndenumerate(cm):
        plt.text(j, i, int(val), ha='center', va='center')
    plt.colorbar()
    plt.savefig(os.path.join('reports', 'demo', f'{algo}_confusion.png'))
    plt.close()

    # save ROC
    if fpr is not None:
        plt.figure(figsize=(4,3))
        plt.plot(fpr, tpr, label=f'AUC={roc_auc:.3f}')
        plt.plot([0,1],[0,1],'--', color='gray')
        plt.title(f'{algo} ROC')
        plt.legend()
        plt.savefig(os.path.join('reports', 'demo', f'{algo}_roc.png'))
        plt.close()

# comparison chart
algos = list(metrics_by_algo.keys())
acc = [metrics_by_algo[a].get('Accuracy', 0) for a in algos]
prec = [metrics_by_algo[a].get('Precision', 0) for a in algos]
rec = [metrics_by_algo[a].get('Recall', 0) for a in algos]
f1 = [metrics_by_algo[a].get('F1 Score', 0) for a in algos]

x = range(len(algos))
plt.figure(figsize=(8,4))
w = 0.18
plt.bar([p - 1.5*w for p in x], acc, width=w, label='Accuracy')
plt.bar([p - 0.5*w for p in x], prec, width=w, label='Precision')
plt.bar([p + 0.5*w for p in x], rec, width=w, label='Recall')
plt.bar([p + 1.5*w for p in x], f1, width=w, label='F1')
plt.xticks(x, algos, rotation=20)
plt.ylim(0,1)
plt.legend()
plt.title('Algorithm comparison')
plt.tight_layout()
plt.savefig(os.path.join('reports', 'demo', 'comparison.png'))
plt.close()

print('Artifacts saved to reports/demo')
