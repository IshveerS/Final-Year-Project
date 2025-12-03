# Breast Cancer Diagnosis App (BC-SLS)

Final Year Project (FYP) — Ishveer Singh

This repository contains the Final Year Project (FYP) desktop application for breast cancer diagnosis research. The app provides a simple GUI to load a breast-cancer dataset, preprocess data, train and tune multiple machine learning algorithms, visualize evaluation metrics (confusion matrix, ROC/AUC), and export reports and trained models for reproducibility. The goal is to explore model performance and interpretability for the breast cancer classification task and produce reproducible artifacts for evaluation and the final report.

Features added in this workspace:

- Dataset preview with horizontal scrolling and column auto-sizing
- Dataset validation (missing values, non-numeric columns, target checks)
- Train multiple algorithms: Random Forest, SVM, Logistic Regression, KNN
- Per-algorithm detailed dialog with Confusion Matrix and ROC (+AUC)
- Save per-algorithm visualizations as PNG and multi-page PDF reports
- Export overall comparison chart PNG and multi-page PDF (includes dataset summary and per-algorithm pages)
- Save trained models (.joblib) and load them later to evaluate on a dataset
- Unit tests for preprocessing, training and evaluation code (pytest)

Quick start
-----------

1. Create & activate the virtual environment (Windows PowerShell):

```powershell
cd "<project-root>"
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run the GUI:

```powershell
python .\main.py
```

Using the GUI
-------------
- Click `Browse CSV` and select a CSV file (expected: features in columns, target in the last column).
- The Dataset tab shows the preview, sample count, feature count and a validation status. Use the `Validate` button to re-check the loaded dataset.
- Select one or more algorithms then click `Train & Evaluate`. Results appear in the Results tab.
- Select a metrics row and click `Details` to open a separate dialog showing confusion matrix and ROC curve. From that dialog you can save a PNG or PDF for the algorithm.
- You can save a trained model (joblib) from the Results tab and re-load it later using `Load Model (.joblib)`.
- Use `Export Charts PDF` and `Save Comparison PNG` to export the overall comparison and per-algorithm pages.

Developer notes
---------------
- Unit tests live under `tests/` — run `pytest` to run tests.
- The preprocessing and training code is in `ml_models/`.

Packaging
---------
If you want to create a single-file executable (Windows) use PyInstaller. A helper script is provided in `scripts/build_exe.ps1`.
Example steps (PowerShell):

```powershell
# Activate your venv
.\.venv\Scripts\Activate.ps1
# Run the helper script
.\scripts\build_exe.ps1
```

Note: PyInstaller may require additional tinkering (hidden imports) depending on your environment. Testing the generated executable on a clean machine is recommended.

Demo artifacts (optional)
------------------------
You can produce a set of demo images (comparison chart, per-algorithm ROC and confusion matrices) using the helper script:

```powershell
.
.\.venv\Scripts\Activate.ps1
python .\scripts\generate_demo_artifacts.py
```

The script writes PNG files to `reports/demo/` which you can include in your final project report or presentation.