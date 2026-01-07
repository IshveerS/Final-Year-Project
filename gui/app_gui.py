import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pandas as pd
import threading
import io
from ml_models.model_trainer import train_model, tune_model
from ml_models.data_preprocessing import preprocess_data
from ml_models.evaluation_metrics import evaluate_model

# plotting
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import joblib
import os
import json
import csv
from datetime import datetime


class BreastCancerApp:
    ALGORITHMS = ["Random Forest", "Support Vector Machine", "Logistic Regression", "K-Nearest Neighbors"]

    def __init__(self):
        self.window = tk.Tk()
        self.window.title("Breast Cancer Detection System (BC-SLS)")
        self.window.geometry("1100x700")

        self.dataset = None
        self.metrics_by_algo = {}
        self.reports_by_algo = {}
        self.loaded_models = {}
        self.tune_results_by_algo = {}
        # preprocessing options controlled from UI
        self.preprocess_options = {'impute': 'raise', 'feature_selection': None}
        self.tune_results_by_algo = {}

        # no freeze/auto-fit UI by default (reverted to single preview tree)
        self._build_ui()

    def _build_ui(self):
        # Top controls
        top_frame = ttk.Frame(self.window)
        top_frame.pack(fill='x', padx=8, pady=6)

        ttk.Label(top_frame, text="Dataset:").grid(row=0, column=0, sticky='w')
        ttk.Button(top_frame, text="Browse CSV", command=self.load_dataset).grid(row=0, column=1, padx=6)
        ttk.Button(top_frame, text="Validate", command=lambda: self._validate_dataset(self.dataset)).grid(row=0, column=3, padx=6)
        # NOTE: Auto-fit and freeze features removed — single preview with horizontal scrollbar is used
        self.dataset_label = ttk.Label(top_frame, text="No dataset loaded", foreground='red')
        self.dataset_label.grid(row=0, column=2, sticky='w')

        # Algorithm selection (multi)
        algo_frame = ttk.LabelFrame(self.window, text="Select Algorithms")
        algo_frame.pack(side='left', fill='y', padx=8, pady=6)
        self.algo_vars = {}
        for i, name in enumerate(self.ALGORITHMS):
            var = tk.BooleanVar(value=False)
            cb = ttk.Checkbutton(algo_frame, text=name, variable=var)
            cb.pack(anchor='w', padx=6, pady=2)
            self.algo_vars[name] = var

        ttk.Button(algo_frame, text="Train & Evaluate", command=self.start_training).pack(pady=8)
        ttk.Button(algo_frame, text="Tune Hyperparams", command=self.start_tuning).pack(pady=4)
        ttk.Button(algo_frame, text="Load Model (.joblib)", command=self.load_model).pack(pady=4)
        ttk.Button(algo_frame, text="Export Metrics CSV", command=self.export_metrics_csv).pack(pady=2)

        self.progress = ttk.Progressbar(algo_frame, orient='horizontal', length=200, mode='determinate')
        self.progress.pack(pady=6)
        self.status_label = ttk.Label(algo_frame, text="Idle")
        self.status_label.pack()

        # Right side: Notebook for dataset, results and charts
        right = ttk.Notebook(self.window)
        right.pack(side='right', expand=True, fill='both', padx=8, pady=6)

        # Dataset tab
        self.tab_data = ttk.Frame(right)
        right.add(self.tab_data, text='Dataset')
        self._build_dataset_tab(self.tab_data)

        # Results tab
        self.tab_results = ttk.Frame(right)
        right.add(self.tab_results, text='Results')
        self._build_results_tab(self.tab_results)

        # Charts tab
        self.tab_charts = ttk.Frame(right)
        right.add(self.tab_charts, text='Charts')
        self._build_charts_tab(self.tab_charts)

    def _build_dataset_tab(self, parent):
        info_frame = ttk.Frame(parent)
        info_frame.pack(fill='x', padx=6, pady=6)
        self.samples_label = ttk.Label(info_frame, text='Samples: -')
        self.samples_label.pack(side='left', padx=6)
        self.features_label = ttk.Label(info_frame, text='Features: -')
        self.features_label.pack(side='left', padx=6)
        self.classdist_label = ttk.Label(info_frame, text='Class dist: -')
        self.classdist_label.pack(side='left', padx=6)
        self.validation_label = ttk.Label(info_frame, text='Validation: -')
        self.validation_label.pack(side='right', padx=6)

        # Sample preview
        preview_frame = ttk.Frame(parent)
        preview_frame.pack(expand=True, fill='both', padx=6, pady=6)

        # Use grid so we can attach both vertical and horizontal scrollbars
        preview_frame.grid_rowconfigure(0, weight=1)
        preview_frame.grid_columnconfigure(0, weight=1)

        # Single treeview with horizontal scrollbar at the bottom
        self.tree = ttk.Treeview(preview_frame, show='headings')
        self.tree.grid(row=0, column=0, sticky='nsew')

        vscroll = ttk.Scrollbar(preview_frame, orient='vertical', command=self.tree.yview)
        vscroll.grid(row=0, column=1, sticky='ns')
        hscroll = ttk.Scrollbar(preview_frame, orient='horizontal', command=self.tree.xview)
        hscroll.grid(row=1, column=0, sticky='ew')

        self.tree.configure(yscrollcommand=vscroll.set, xscrollcommand=hscroll.set)

        # Preprocessing controls
        prep_frame = ttk.Frame(parent)
        prep_frame.pack(fill='x', padx=6, pady=2)

        ttk.Label(prep_frame, text='Impute:').pack(side='left', padx=(0,4))
        self.impute_var = tk.StringVar(value='raise')
        impute_cb = ttk.Combobox(prep_frame, textvariable=self.impute_var, values=('raise','drop','mean','median'), width=8, state='readonly')
        impute_cb.pack(side='left')

        self.use_fs = tk.BooleanVar(value=False)
        ttk.Checkbutton(prep_frame, text='Select top k features', variable=self.use_fs).pack(side='left', padx=8)
        self.fs_k_var = tk.IntVar(value=10)
        ttk.Spinbox(prep_frame, from_=1, to=30, textvariable=self.fs_k_var, width=4).pack(side='left')
        ttk.Button(prep_frame, text='Apply options', command=self._apply_preprocess_options).pack(side='left', padx=8)

    def _build_results_tab(self, parent):
        # Metrics table
        self.metrics_table = ttk.Treeview(parent, columns=('Algorithm','Accuracy','Precision','Recall','F1'), show='headings')
        for c in ('Algorithm','Accuracy','Precision','Recall','F1'):
            self.metrics_table.heading(c, text=c)
        self.metrics_table.pack(expand=True, fill='both', padx=6, pady=6)
        # Details / Export buttons
        btn_frame = ttk.Frame(parent)
        btn_frame.pack(fill='x', padx=6, pady=4)
        ttk.Button(btn_frame, text='Details', command=self.show_selected_details).pack(side='left', padx=4)
        ttk.Button(btn_frame, text='Save Selected Model', command=self.save_selected_model).pack(side='left', padx=4)
        ttk.Button(btn_frame, text='Save Comparison PNG', command=self.save_comparison_png).pack(side='left', padx=4)
        ttk.Button(btn_frame, text='Export Charts PDF', command=self.export_charts_pdf).pack(side='left', padx=4)

    def _build_charts_tab(self, parent):
        # placeholder for matplotlib canvas
        self.fig = Figure(figsize=(6,5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.get_tk_widget().pack(expand=True, fill='both')

    def load_dataset(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
        try:
            df = pd.read_csv(file_path)
        except Exception as e:
            messagebox.showerror('Error', f'Could not read CSV: {e}')
            return

        self.dataset = df
        self.dataset_label.config(text=file_path, foreground='green')
        # update dataset tab
        self._update_dataset_info()
        # run validation automatically
        self._validate_dataset(self.dataset)

    def _validate_dataset(self, df: pd.DataFrame):
        """Validate dataset structure/content and update UI with results.

        Checks performed:
        - At least 2 columns (features + target)
        - Missing values count per column
        - Non-numeric feature columns (attempt to coerce)
        - Target (last) column sanity
        Returns a dict with the validation summary.
        """
        if df is None:
            messagebox.showinfo('Validate dataset', 'No dataset loaded')
            self.validation_label.config(text='Validation: no dataset', foreground='red')
            return {'valid': False, 'reason': 'no dataset'}

        issues = []
        n_cols = df.shape[1]
        if n_cols < 2:
            issues.append('Dataset must have at least 2 columns (features + target)')

        # missing values
        missing = df.isna().sum()
        missing_info = missing[missing > 0].to_dict()
        if missing_info:
            issues.append(f'Missing values in columns: {missing_info}')

        # check numeric features (assume last column is target)
        non_numeric_cols = []
        for c in df.columns[:-1]:
            if not pd.api.types.is_numeric_dtype(df[c]):
                # try coercing and count how many are coerced to NaN
                coerced = pd.to_numeric(df[c], errors='coerce')
                coerced_nans = coerced.isna().sum()
                if coerced_nans > 0:
                    non_numeric_cols.append({'column': c, 'coerced_nans': int(coerced_nans)})

        if non_numeric_cols:
            issues.append(f'Non-numeric feature columns (coercion required): {non_numeric_cols}')

        # target sanity: ensure at least two unique classes
        try:
            target = df.iloc[:, -1]
            unique_vals = target.dropna().unique().tolist()
            if len(unique_vals) < 2:
                issues.append(f'Target column has <2 unique values: {unique_vals}')
        except Exception:
            issues.append('Could not inspect target column')

        summary = {
            'valid': len(issues) == 0,
            'issues': issues,
            'n_columns': n_cols,
            'missing': missing_info,
            'non_numeric': non_numeric_cols,
            'target_unique': unique_vals if 'unique_vals' in locals() else None,
        }

        if summary['valid']:
            self.validation_label.config(text='Validation: OK', foreground='green')
            messagebox.showinfo('Validate dataset', 'Validation OK — dataset looks good for training')
        else:
            self.validation_label.config(text='Validation: issues', foreground='orange')
            # present a concise message
            short = '\n'.join(str(i) for i in issues[:6])
            messagebox.showwarning('Dataset validation issues', f'Some issues were found:\n{short}')

        return summary

    def _update_dataset_info(self):
        if self.dataset is None:
            return
        n_samples = self.dataset.shape[0]
        n_features = self.dataset.shape[1] - 1
        self.samples_label.config(text=f'Samples: {n_samples}')
        self.features_label.config(text=f'Features: {n_features}')
        # class distribution
        try:
            dist = self.dataset.iloc[:,-1].value_counts().to_dict()
        except Exception:
            dist = {}
        self.classdist_label.config(text=f'Class dist: {dist}')

        # populate preview tree
        self.tree.delete(*self.tree.get_children())
        cols = list(self.dataset.columns)
        # set column widths dynamically based on header and a few sample rows
        sample_rows = self.dataset.head(10).values.tolist()

        cols = list(self.dataset.columns)
        self.tree['columns'] = cols
        # set column widths dynamically based on header and a few sample rows
        for i, c in enumerate(cols):
            self.tree.heading(c, text=c)
            max_chars = len(str(c))
            for r in sample_rows:
                try:
                    max_chars = max(max_chars, len(str(r[i])))
                except Exception:
                    continue
            # convert chars to pixel width (approx 8px per char) and clamp
            width_px = max(80, min(max_chars * 8 + 20, 320))
            self.tree.column(c, width=width_px, anchor='center', stretch=False)
        # insert first 10 rows
        # insert first 10 rows into the tree
        for _, row in self.dataset.head(10).iterrows():
            self.tree.insert('', 'end', values=list(row.values))

    def _apply_preprocess_options(self):
        impute = self.impute_var.get()
        use_fs = bool(self.use_fs.get())
        fs_k = int(self.fs_k_var.get()) if use_fs else None
        self.preprocess_options['impute'] = impute
        self.preprocess_options['feature_selection'] = {'method': 'kbest', 'k': fs_k} if use_fs else None
        messagebox.showinfo('Preprocessing', f'Options applied: impute={impute}, feature_selection={self.preprocess_options["feature_selection"]}')
        # refresh preview (auto-fit will be manual)
        self._update_dataset_info()

    # (Previously there were helper functions for the frozen-two-tree preview and auto-fit.)
    # These features have been removed and the preview now uses a single Treeview with
    # a horizontal scrollbar at the bottom.

    def start_training(self):
        if self.dataset is None:
            messagebox.showerror('Error', 'Please load a dataset first')
            return
        selected = [name for name, var in self.algo_vars.items() if var.get()]
        if not selected:
            messagebox.showerror('Error', 'Select at least one algorithm')
            return

        # run training in separate thread to keep UI responsive
        t = threading.Thread(target=self._train_and_evaluate, args=(selected,), daemon=True)
        t.start()

    def start_tuning(self):
        if self.dataset is None:
            messagebox.showerror('Error', 'Load a dataset first')
            return
        selected = [name for name, var in self.algo_vars.items() if var.get()]
        if not selected:
            messagebox.showerror('Error', 'Select exactly one algorithm to tune')
            return
        if len(selected) > 1:
            messagebox.showerror('Error', 'Select exactly one algorithm to tune')
            return

        algo = selected[0]
        t = threading.Thread(target=self._tune_and_report, args=(algo,), daemon=True)
        t.start()

    def _tune_and_report(self, algo):
        try:
            self._set_status(f'Tuning {algo}...')
            best_est, best_params, best_score, cv_results = tune_model(
                self.dataset,
                algo,
                cv=4,
                scoring='roc_auc',
                impute=self.preprocess_options.get('impute'),
                feature_selection=self.preprocess_options.get('feature_selection')
            )
            self.tune_results_by_algo[algo] = {
                'estimator': best_est,
                'params': best_params,
                'score': best_score,
                'cv_results': cv_results
            }

            # update a metrics entry so user can see tuned score
            self.metrics_by_algo[f'{algo} (tuned)'] = {'AUC': float(best_score)}
            self.window.after(0, self._update_metrics_table)
            self.window.after(0, self._plot_comparison)
            self._set_status('Tuning completed')
            messagebox.showinfo('Tuning complete', f'Best params for {algo}:\n{best_params}\nAUC: {best_score:.4f}')
        except Exception as e:
            self._set_status('Tuning failed')
            messagebox.showerror('Tuning error', f'Tuning failed for {algo}: {e}')

    def _train_and_evaluate(self, algorithms):
        total = len(algorithms)
        self.metrics_by_algo.clear()
        self.reports_by_algo.clear()
        self.progress['maximum'] = total
        self.progress['value'] = 0

        for i, algo in enumerate(algorithms, start=1):
            self._set_status(f'Training: {algo} ({i}/{total})')
            try:
                model, _, y_test, y_pred, y_score, report = train_model(self.dataset, algo, impute=self.preprocess_options.get('impute'), feature_selection=self.preprocess_options.get('feature_selection'))
            except Exception as e:
                self._set_status(f'Error training {algo}: {e}')
                messagebox.showerror('Training error', f'Algorithm {algo} failed:\n{e}')
                continue

            metrics = evaluate_model(y_test, y_pred)
            # try compute AUC
            try:
                if y_score is not None:
                    fpr, tpr, _ = roc_curve(y_test, y_score)
                    roc_auc = auc(fpr, tpr)
                else:
                    roc_auc = None
            except Exception:
                roc_auc = None

            metrics['AUC'] = roc_auc if roc_auc is not None else 0.0
            self.metrics_by_algo[algo] = metrics
            self.reports_by_algo[algo] = {'model': model, 'report': report, 'confusion': confusion_matrix(y_test, y_pred), 'y_test': y_test, 'y_pred': y_pred, 'y_score': y_score}

            # log experiment for training run
            try:
                self._log_experiment(algo, metrics, report)
            except Exception:
                pass

            # update UI per algorithm
            self.window.after(0, self._update_metrics_table)
            self.window.after(0, self._plot_comparison)

            self.progress['value'] = i

        self._set_status('Training completed')

    def _update_metrics_table(self):
        # clear
        self.metrics_table.delete(*self.metrics_table.get_children())
        for algo, m in self.metrics_by_algo.items():
            self.metrics_table.insert('', 'end', values=(algo, f"{m.get('Accuracy',0):.4f}", f"{m.get('Precision',0):.4f}", f"{m.get('Recall',0):.4f}", f"{m.get('F1 Score',0):.4f}"))

    def _plot_comparison(self):
        # Bar chart comparing Accuracy/Precision/Recall/F1 across algorithms
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        algos = list(self.metrics_by_algo.keys())
        if not algos:
            self.canvas.draw()
            return

        acc = [self.metrics_by_algo[a].get('Accuracy',0) for a in algos]
        prec = [self.metrics_by_algo[a].get('Precision',0) for a in algos]
        rec = [self.metrics_by_algo[a].get('Recall',0) for a in algos]
        f1 = [self.metrics_by_algo[a].get('F1 Score',0) for a in algos]

        x = range(len(algos))
        w = 0.18
        ax.bar([p - 1.5*w for p in x], acc, width=w, label='Accuracy')
        ax.bar([p - 0.5*w for p in x], prec, width=w, label='Precision')
        ax.bar([p + 0.5*w for p in x], rec, width=w, label='Recall')
        ax.bar([p + 1.5*w for p in x], f1, width=w, label='F1')

        ax.set_xticks(x)
        ax.set_xticklabels(algos, rotation=20)
        ax.set_ylim(0,1)
        ax.set_ylabel('Score')
        ax.legend()
        ax.set_title('Algorithm comparison')
        self.canvas.draw()

    def show_selected_details(self):
        sel = self.metrics_table.selection()
        if not sel:
            messagebox.showinfo('Info', 'Select an algorithm row and click Details')
            return
        item = self.metrics_table.item(sel[0])
        algo = item['values'][0]
        self.show_classification_report_dialog(algo)

    def show_classification_report_dialog(self, algo_name: str):
        """Display detailed classification report dialog as per wireframe 4.3.7"""
        info = self.reports_by_algo.get(algo_name)
        if info is None:
            messagebox.showerror('Error', f'No report available for {algo_name}')
            return
        
        metrics = self.metrics_by_algo.get(algo_name, {})
        report_dict = info.get('report', {})
        y_test = info.get('y_test')
        y_pred = info.get('y_pred')
        
        if y_test is None or y_pred is None:
            messagebox.showerror('Error', 'Test data not available')
            return
        
        # Generate sklearn classification report
        try:
            clf_report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        except Exception as e:
            messagebox.showerror('Error', f'Could not generate report: {e}')
            return
        
        # Create dialog
        top = tk.Toplevel(self.window)
        top.title(f'Classification Report - {algo_name}')
        top.geometry('700x750')
        top.resizable(True, True)
        
        # Main scrollable frame
        canvas = tk.Canvas(top)
        scrollbar = ttk.Scrollbar(top, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Algorithm Details Section
        details_frame = ttk.LabelFrame(scrollable_frame, text="Algorithm Details", padding=10)
        details_frame.pack(fill='x', padx=10, pady=5)
        
        dataset_name = os.path.basename(getattr(self, 'dataset_path', 'Unknown'))
        training_date = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        n_samples = report_dict.get('n_samples', 'N/A')
        n_features = report_dict.get('n_features', 'N/A')
        n_test = len(y_test)
        n_train = n_samples - n_test if isinstance(n_samples, int) else 'N/A'
        
        # Get unique classes
        unique_classes = sorted(set(list(y_test) + list(y_pred)))
        class_labels = ', '.join(str(c) for c in unique_classes)
        
        details_text = f"""Algorithm: {algo_name}
Dataset: {dataset_name}
Training Date: {training_date}

Samples (Train/Test): {n_train} / {n_test}
Features: {n_features}
Classes: {len(unique_classes)} ({class_labels})"""
        
        ttk.Label(details_frame, text=details_text, justify='left', font=('Courier', 9)).pack(anchor='w')
        
        # Per-Class Metrics Section
        per_class_frame = ttk.LabelFrame(scrollable_frame, text="Per-Class Metrics", padding=10)
        per_class_frame.pack(fill='x', padx=10, pady=5)
        
        # Create table for per-class metrics
        metrics_tree = ttk.Treeview(per_class_frame, columns=('Class', 'Precision', 'Recall', 'F1-Score', 'Support'), 
                                    show='headings', height=len(unique_classes))
        metrics_tree.heading('Class', text='Class')
        metrics_tree.heading('Precision', text='Precision')
        metrics_tree.heading('Recall', text='Recall')
        metrics_tree.heading('F1-Score', text='F1-Score')
        metrics_tree.heading('Support', text='Support')
        
        metrics_tree.column('Class', width=80, anchor='center')
        metrics_tree.column('Precision', width=100, anchor='center')
        metrics_tree.column('Recall', width=100, anchor='center')
        metrics_tree.column('F1-Score', width=100, anchor='center')
        metrics_tree.column('Support', width=80, anchor='center')
        
        # Add per-class data
        for class_label in unique_classes:
            class_key = str(class_label)
            if class_key in clf_report:
                class_data = clf_report[class_key]
                metrics_tree.insert('', 'end', values=(
                    class_label,
                    f"{class_data.get('precision', 0):.4f}",
                    f"{class_data.get('recall', 0):.4f}",
                    f"{class_data.get('f1-score', 0):.4f}",
                    int(class_data.get('support', 0))
                ))
        
        metrics_tree.pack(fill='x', pady=5)
        
        # Overall Metrics Section
        overall_frame = ttk.LabelFrame(scrollable_frame, text="Overall Metrics", padding=10)
        overall_frame.pack(fill='x', padx=10, pady=5)
        
        accuracy = metrics.get('Accuracy', 0)
        n_correct = int(accuracy * n_test) if isinstance(n_test, int) else 'N/A'
        
        macro_avg = clf_report.get('macro avg', {})
        weighted_avg = clf_report.get('weighted avg', {})
        
        overall_text = f"""Accuracy:          {accuracy:.4f}  ({n_correct}/{n_test} correct)

Macro Average:
  Precision:       {macro_avg.get('precision', 0):.4f}
  Recall:          {macro_avg.get('recall', 0):.4f}
  F1-Score:        {macro_avg.get('f1-score', 0):.4f}

Weighted Average:
  Precision:       {weighted_avg.get('precision', 0):.4f}
  Recall:          {weighted_avg.get('recall', 0):.4f}
  F1-Score:        {weighted_avg.get('f1-score', 0):.4f}"""
        
        ttk.Label(overall_frame, text=overall_text, justify='left', font=('Courier', 9)).pack(anchor='w')
        
        # Training Parameters Section
        params_frame = ttk.LabelFrame(scrollable_frame, text="Training Parameters", padding=10)
        params_frame.pack(fill='x', padx=10, pady=5)
        
        feature_selection = self.preprocess_options.get('feature_selection')
        fs_text = f"SelectKBest (k={feature_selection.get('k')})" if feature_selection else "None"
        impute_strategy = self.preprocess_options.get('impute', 'raise')
        
        params_text = f"""Test Size: 0.20 (20%)
Random State: 42
Preprocessing: StandardScaler
Feature Selection: {fs_text}
Missing Value Strategy: {impute_strategy}"""
        
        ttk.Label(params_frame, text=params_text, justify='left', font=('Courier', 9)).pack(anchor='w')
        
        # Button frame
        button_frame = ttk.Frame(scrollable_frame)
        button_frame.pack(fill='x', padx=10, pady=10)
        
        def export_text_report():
            path = filedialog.asksaveasfilename(
                defaultextension='.txt',
                filetypes=[('Text File', '*.txt')],
                initialfile=f'{algo_name}_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
            )
            if not path:
                return
            
            try:
                with open(path, 'w') as f:
                    f.write(f"Classification Report - {algo_name}\n")
                    f.write(f"Generated: {training_date}\n\n")
                    f.write("=== Algorithm Details ===\n")
                    f.write(f"Algorithm: {algo_name}\n")
                    f.write(f"Dataset: {dataset_name}\n")
                    f.write(f"Samples: {n_train} (train), {n_test} (test)\n")
                    f.write(f"Features: {n_features}\n")
                    f.write(f"Classes: {len(unique_classes)} ({class_labels})\n\n")
                    
                    f.write("=== Per-Class Metrics ===\n")
                    f.write(f"{'Class':<10}{'Precision':<12}{'Recall':<12}{'F1-Score':<12}{'Support':<10}\n")
                    for class_label in unique_classes:
                        class_key = str(class_label)
                        if class_key in clf_report:
                            cd = clf_report[class_key]
                            f.write(f"{str(class_label):<10}{cd.get('precision', 0):<12.4f}{cd.get('recall', 0):<12.4f}")
                            f.write(f"{cd.get('f1-score', 0):<12.4f}{int(cd.get('support', 0)):<10}\n")
                    
                    f.write("\n=== Overall Metrics ===\n")
                    f.write(f"Accuracy: {accuracy:.4f} ({n_correct}/{n_test})\n\n")
                    f.write("Macro Average:\n")
                    f.write(f"  Precision: {macro_avg.get('precision', 0):.4f}\n")
                    f.write(f"  Recall: {macro_avg.get('recall', 0):.4f}\n")
                    f.write(f"  F1-Score: {macro_avg.get('f1-score', 0):.4f}\n\n")
                    f.write("Weighted Average:\n")
                    f.write(f"  Precision: {weighted_avg.get('precision', 0):.4f}\n")
                    f.write(f"  Recall: {weighted_avg.get('recall', 0):.4f}\n")
                    f.write(f"  F1-Score: {weighted_avg.get('f1-score', 0):.4f}\n\n")
                    
                    f.write("=== Training Parameters ===\n")
                    f.write(f"Test Size: 0.20\n")
                    f.write(f"Random State: 42\n")
                    f.write(f"Preprocessing: StandardScaler\n")
                    f.write(f"Feature Selection: {fs_text}\n")
                    f.write(f"Missing Value Strategy: {impute_strategy}\n")
                
                messagebox.showinfo('Exported', f'Report saved to {path}')
            except Exception as e:
                messagebox.showerror('Error', f'Could not export report: {e}')
        
        def show_charts():
            """Show the confusion matrix and ROC curve visualization"""
            top.destroy()
            self.show_algo_details(algo_name)
        
        ttk.Button(button_frame, text='OK', command=top.destroy).pack(side='left', padx=5)
        ttk.Button(button_frame, text='Export', command=export_text_report).pack(side='left', padx=5)
        ttk.Button(button_frame, text='View Charts', command=show_charts).pack(side='left', padx=5)
        
        # Pack canvas and scrollbar
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Bind mousewheel
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        # Cleanup binding on close
        def on_close():
            canvas.unbind_all("<MouseWheel>")
            top.destroy()
        
        top.protocol("WM_DELETE_WINDOW", on_close)
        
        # Bind Escape key
        top.bind('<Escape>', lambda e: on_close())

    def show_algo_details(self, algo_name: str):
        # Open a separate dialog showing confusion matrix and ROC curve for the algorithm
        info = self.reports_by_algo.get(algo_name)
        if info is None:
            messagebox.showerror('Error', f'No report available for {algo_name}')
            return

        top = tk.Toplevel(self.window)
        top.title(f'Details - {algo_name}')
        top.geometry('800x600')

        fig = Figure(figsize=(8,6), dpi=100)
        ax1 = fig.add_subplot(121)
        ax2 = fig.add_subplot(122)

        # Confusion matrix
        cm = info.get('confusion')
        if cm is None:
            ax1.text(0.5, 0.5, 'No confusion matrix', ha='center')
        else:
            ax1.imshow(cm, cmap='Blues')
            ax1.set_title('Confusion Matrix')
            ax1.set_xlabel('Predicted')
            ax1.set_ylabel('Actual')
            for (i, j), val in np.ndenumerate(cm):
                ax1.text(j, i, int(val), ha='center', va='center', color='black')

        # ROC
        y_test = info.get('y_test')
        y_score = info.get('y_score')
        if y_score is None:
            ax2.text(0.5, 0.5, 'No score/probabilities available for ROC', ha='center')
            ax2.set_title('ROC Curve')
        else:
            try:
                fpr, tpr, _ = roc_curve(y_test, y_score)
                roc_auc = auc(fpr, tpr)
                ax2.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}')
                ax2.plot([0,1],[0,1],'--', color='gray')
                ax2.set_title('ROC Curve')
                ax2.set_xlabel('False Positive Rate')
                ax2.set_ylabel('True Positive Rate')
                ax2.legend()
            except Exception as e:
                ax2.text(0.5, 0.5, f'Error plotting ROC: {e}', ha='center')

        canvas = FigureCanvasTkAgg(fig, master=top)
        canvas.get_tk_widget().pack(expand=True, fill='both')

        ctrl = ttk.Frame(top)
        ctrl.pack(fill='x', pady=6)
        ttk.Button(ctrl, text='Save PNG', command=lambda: self._save_algo_png(fig, algo_name)).pack(side='left', padx=4)
        ttk.Button(ctrl, text='Save PDF', command=lambda: self._export_algo_pdf(fig, algo_name)).pack(side='left', padx=4)
        ttk.Button(ctrl, text='Feature importance', command=lambda: self._show_feature_importance(algo_name)).pack(side='left', padx=4)

    def _save_algo_png(self, fig: Figure, algo_name: str):
        path = filedialog.asksaveasfilename(defaultextension='.png', filetypes=[('PNG Image','*.png')], initialfile=f'{algo_name}_details.png')
        if not path:
            return
        try:
            fig.savefig(path)
            messagebox.showinfo('Saved', f'Chart saved to {path}')
        except Exception as e:
            messagebox.showerror('Error', f'Could not save PNG: {e}')

    def _export_algo_pdf(self, fig: Figure, algo_name: str):
        path = filedialog.asksaveasfilename(defaultextension='.pdf', filetypes=[('PDF','*.pdf')], initialfile=f'{algo_name}_report.pdf')
        if not path:
            return
        try:
            with PdfPages(path) as pdf:
                # add the details figure
                pdf.savefig(fig)

                # add a dataset & preprocessing summary page
                report = self.reports_by_algo.get(algo_name, {}).get('report')
                summary_fig = Figure(figsize=(8.27, 11.69))
                sa = summary_fig.add_subplot(111)
                sa.axis('off')
                lines = [f"Algorithm: {algo_name}"]
                # dataset summary
                try:
                    if self.dataset is not None:
                        n_samples = self.dataset.shape[0]
                        n_features = self.dataset.shape[1] - 1
                        lines.append(f"Dataset samples: {n_samples}")
                        lines.append(f"Dataset features: {n_features}")
                        lines.append(f"Class distribution: {self.dataset.iloc[:,-1].value_counts().to_dict()}")
                except Exception:
                    pass

                # preprocessing report (may be dict or simple list)
                if report is None:
                    lines.append('\nPreprocessing: none available')
                else:
                    lines.append('\nPreprocessing report:')
                    if isinstance(report, dict):
                        for k, v in report.items():
                            lines.append(f" - {k}: {v}")
                    elif isinstance(report, (list, tuple)):
                        # maybe a list of feature names
                        lines.append(' - features: ' + ', '.join(str(x) for x in (report[:20] if len(report) > 20 else report)))
                    else:
                        lines.append(f" - {report}")

                sa.text(0.01, 0.99, '\n'.join(lines), va='top', fontsize=10)
                pdf.savefig(summary_fig)

                # add a metrics table page
                metrics = self.metrics_by_algo.get(algo_name, {})
                metrics_fig = Figure(figsize=(8.27, 11.69))
                ma = metrics_fig.add_subplot(111)
                ma.axis('off')
                rows = [f"{k}: {v}" for k, v in metrics.items()]
                text = "Metrics:\n" + '\n'.join(rows) if rows else 'Metrics: none'
                ma.text(0.01, 0.99, text, va='top', fontsize=10)
                pdf.savefig(metrics_fig)
            messagebox.showinfo('Saved', f'PDF saved to {path}')
        except Exception as e:
            messagebox.showerror('Error', f'Could not save PDF: {e}')

    def _show_feature_importance(self, algo_name: str):
        info = self.reports_by_algo.get(algo_name)
        if not info or 'model' not in info:
            messagebox.showinfo('Feature importance', f'No trained model available for {algo_name}')
            return

        model = info['model']
        report = info.get('report')
        if isinstance(report, dict) and 'feature_names' in report:
            feature_names = report['feature_names']
        elif isinstance(report, (list, tuple)):
            feature_names = list(report)
        elif self.dataset is not None:
            feature_names = list(self.dataset.columns[:-1])
        else:
            feature_names = None

        importances = None
        try:
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
            elif hasattr(model, 'coef_'):
                arr = getattr(model, 'coef_')
                importances = abs(arr).mean(axis=0)
        except Exception:
            importances = None

        if importances is None or feature_names is None:
            messagebox.showinfo('Feature importance', 'Feature importance not available for this model')
            return

        # plot top features
        try:
            pairs = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
            names = [p[0] for p in pairs][:20]
            vals = [p[1] for p in pairs][:20]

            fig = Figure(figsize=(6,4), dpi=100)
            ax = fig.add_subplot(111)
            ax.barh(range(len(names))[::-1], vals, color='tab:blue')
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names[::-1])
            ax.set_title(f'Feature importance — {algo_name}')

            top = tk.Toplevel(self.window)
            top.title(f'Feature importance — {algo_name}')
            canvas = FigureCanvasTkAgg(fig, master=top)
            canvas.get_tk_widget().pack(expand=True, fill='both')
        except Exception as e:
            messagebox.showerror('Error', f'Could not draw feature importance: {e}')

    def save_comparison_png(self):
        path = filedialog.asksaveasfilename(defaultextension='.png', filetypes=[('PNG Image','*.png')], initialfile='comparison.png')
        if not path:
            return
        try:
            self.fig.savefig(path)
            messagebox.showinfo('Saved', f'Comparison chart saved to {path}')
        except Exception as e:
            messagebox.showerror('Error', f'Could not save PNG: {e}')

    def save_selected_model(self):
        sel = self.metrics_table.selection()
        if not sel:
            messagebox.showinfo('Info', 'Select an algorithm row to save its model')
            return
        algo = self.metrics_table.item(sel[0])['values'][0]
        info = self.reports_by_algo.get(algo)
        if not info or 'model' not in info:
            messagebox.showerror('Error', f'No trained model available for {algo}')
            return
        model = info['model']
        path = filedialog.asksaveasfilename(defaultextension='.joblib', filetypes=[('Joblib','*.joblib')], initialfile=f'{algo}.joblib')
        if not path:
            return
        try:
            joblib.dump(model, path)
            messagebox.showinfo('Saved', f'Model saved to {path}')
        except Exception as e:
            messagebox.showerror('Error', f'Could not save model: {e}')

    def load_model(self):
        path = filedialog.askopenfilename(filetypes=[('Joblib','*.joblib'), ('Pickle','*.pkl'), ('All','*.*')])
        if not path:
            return
        try:
            model = joblib.load(path)
        except Exception as e:
            messagebox.showerror('Error', f'Could not load model: {e}')
            return

        name = f'Loaded: {os.path.basename(path)}'
        self.loaded_models[name] = model

        # If a dataset is loaded, try to evaluate the model on it
        if self.dataset is None:
            messagebox.showinfo('Loaded model', f'Model loaded as "{name}" — load a dataset to evaluate.')
            return

        try:
            X, y, _ = preprocess_data(self.dataset, impute=self.preprocess_options.get('impute'), feature_selection=self.preprocess_options.get('feature_selection'))
        except Exception as e:
            messagebox.showerror('Error', f'Could not preprocess current dataset for evaluation: {e}')
            return

        try:
            y_pred = model.predict(X)
        except Exception as e:
            messagebox.showerror('Error', f'Model could not predict on the current dataset: {e}')
            return

        # try probability/score
        y_score = None
        try:
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(X)
                classes = getattr(model, 'classes_', None)
                idx = None
                if classes is not None:
                    for i, c in enumerate(classes):
                        try:
                            if float(c) == 1.0:
                                idx = i
                                break
                        except Exception:
                            continue
                if idx is None:
                    idx = -1
                y_score = proba[:, idx]
            elif hasattr(model, 'decision_function'):
                y_score = model.decision_function(X)
        except Exception:
            y_score = None

        # compute metrics and store
        metrics = evaluate_model(y, y_pred)
        try:
            if y_score is not None:
                fpr, tpr, _ = roc_curve(y, y_score)
                metrics['AUC'] = auc(fpr, tpr)
            else:
                metrics['AUC'] = 0.0
        except Exception:
            metrics['AUC'] = 0.0

        self.metrics_by_algo[name] = metrics
        self.reports_by_algo[name] = {
            'model': model,
            'report': None,
            'confusion': confusion_matrix(y, y_pred),
            'y_test': y,
            'y_score': y_score
        }

        self._update_metrics_table()
        self._plot_comparison()
        messagebox.showinfo('Loaded & evaluated', f'Model loaded and evaluated as "{name}"')

    def export_charts_pdf(self):
        path = filedialog.asksaveasfilename(defaultextension='.pdf', filetypes=[('PDF','*.pdf')], initialfile='comparison_report.pdf')
        if not path:
            return
        try:
            with PdfPages(path) as pdf:
                # add comparison chart
                pdf.savefig(self.fig)

                # add a dataset summary page
                ds_fig = Figure(figsize=(8.27, 11.69))
                da = ds_fig.add_subplot(111)
                da.axis('off')
                try:
                    if self.dataset is not None:
                        n_samples = self.dataset.shape[0]
                        n_features = self.dataset.shape[1] - 1
                        class_dist = self.dataset.iloc[:,-1].value_counts().to_dict()
                        lines = [f"Dataset summary:", f"Samples: {n_samples}", f"Features: {n_features}", f"Class distribution: {class_dist}"]
                    else:
                        lines = ['Dataset summary: none']
                except Exception:
                    lines = ['Dataset summary: error reading dataset']
                da.text(0.01, 0.99, '\n'.join(lines), va='top', fontsize=10)
                pdf.savefig(ds_fig)

                # add per-algo detail pages with preprocessing & metrics
                for algo, info in self.reports_by_algo.items():
                    fig = Figure(figsize=(8,6))
                    ax1 = fig.add_subplot(121)
                    ax2 = fig.add_subplot(122)
                    cm = info.get('confusion')
                    if cm is not None:
                        ax1.imshow(cm, cmap='Blues')
                        ax1.set_title('Confusion Matrix')
                        for (i, j), val in np.ndenumerate(cm):
                            ax1.text(j, i, int(val), ha='center', va='center', color='black')

                    y_test = info.get('y_test')
                    y_score = info.get('y_score')
                    if y_score is not None:
                        try:
                            fpr, tpr, _ = roc_curve(y_test, y_score)
                            roc_auc = auc(fpr, tpr)
                            ax2.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}')
                            ax2.plot([0,1],[0,1],'--', color='gray')
                            ax2.set_title('ROC')
                            ax2.legend()
                        except Exception:
                            ax2.text(0.5,0.5,'ROC unavailable',ha='center')

                    pdf.savefig(fig)

                    # add preprocessing/metrics text page for algo
                    details_fig = Figure(figsize=(8.27, 11.69))
                    da = details_fig.add_subplot(111)
                    da.axis('off')
                    lines = [f"Algorithm: {algo}"]
                    report = info.get('report')
                    if report:
                        if isinstance(report, dict):
                            for k, v in report.items():
                                lines.append(f"{k}: {v}")
                        elif isinstance(report, (list, tuple)):
                            lines.append('Features: ' + ', '.join(str(x) for x in (report[:20] if len(report) > 20 else report)))
                        else:
                            lines.append(str(report))
                    metrics = self.metrics_by_algo.get(algo, {})
                    if metrics:
                        lines.append('\nMetrics:')
                        for k, v in metrics.items():
                            lines.append(f" - {k}: {v}")
                    da.text(0.01, 0.99, '\n'.join(lines), va='top', fontsize=10)
                    pdf.savefig(details_fig)
            messagebox.showinfo('Saved', f'PDF saved to {path}')
        except Exception as e:
            messagebox.showerror('Error', f'Could not save PDF: {e}')

    def export_metrics_csv(self):
        if not self.metrics_by_algo:
            messagebox.showinfo('Info', 'No metrics to export')
            return
        file_path = filedialog.asksaveasfilename(defaultextension='.csv', filetypes=[('CSV', '*.csv')])
        if not file_path:
            return
        rows = []
        for algo, m in self.metrics_by_algo.items():
            rows.append({'Algorithm': algo, **{k: m.get(k, '') for k in ['Accuracy','Precision','Recall','F1 Score','AUC']}})
        df = pd.DataFrame(rows)
        try:
            df.to_csv(file_path, index=False)
            messagebox.showinfo('Saved', f'Metrics exported to {file_path}')
        except Exception as e:
            messagebox.showerror('Error', f'Could not save CSV: {e}')

    def _log_experiment(self, algorithm: str, metrics: dict, report: dict | None = None, model_path: str | None = None, notes: str | None = None):
        """Append a small experiment record to reports/experiments.csv for reproducibility.

        Stored fields: timestamp (UTC), dataset_label, algorithm, preprocess_options, metrics (json), report (json), model_path, notes
        """
        os.makedirs('reports', exist_ok=True)
        out = os.path.join('reports', 'experiments.csv')
        dataset_ref = self.dataset_label['text'] if hasattr(self, 'dataset_label') else ''
        entry = {
            'timestamp': datetime.utcnow().isoformat(),
            'dataset': dataset_ref,
            'algorithm': algorithm,
            'preprocess_options': json.dumps(self.preprocess_options),
            'metrics': json.dumps(metrics),
            'report': json.dumps(report) if report is not None else '',
            'model_path': model_path or '',
            'notes': notes or ''
        }

        write_header = not os.path.exists(out)
        with open(out, 'a', newline='', encoding='utf8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=list(entry.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(entry)

    def _set_status(self, text):
        self.status_label.config(text=text)

    def run(self):
        self.window.mainloop()
