import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif


def preprocess_data(df: pd.DataFrame, target_col: str = None, impute: str = 'raise', feature_selection: dict | None = None):
    """Preprocess the input DataFrame.

    - Validates presence of a target column (last column by default)
    - Ensures features are numeric
    - Fills or reports missing values (simple policy: raise)
    - Scales numeric features and returns X, y and a report dict
    """
    if df is None or df.shape[0] == 0:
        raise ValueError("Empty dataframe provided")

    # If no explicit target column provided, assume last column
    if target_col is None:
        target_col = df.columns[-1]

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataframe")

    # Basic report
    report = {
        "n_samples": int(df.shape[0]),
        "n_features": int(df.shape[1]) - 1,
        "feature_names": df.columns[:-1].tolist(),
        "missing_values": df.isnull().sum().to_dict()
    }

    # Separate features and target
    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()

    # Check missing
    if X.isnull().any().any() or y.isnull().any():
        if impute is None or impute == 'raise':
            raise ValueError("Dataset contains missing values. Please clean or impute before training.")
        elif impute == 'drop':
            # drop rows with any missing values
            m = X.isnull().any(axis=1) | y.isnull()
            X = X.loc[~m].reset_index(drop=True)
            y = y.loc[~m].reset_index(drop=True)
        elif impute == 'mean':
            X = X.fillna(X.mean())
            if y.isnull().any():
                y = y.fillna(y.mean())
        elif impute == 'median':
            X = X.fillna(X.median())
            if y.isnull().any():
                y = y.fillna(y.median())
        else:
            raise ValueError(f"Unknown impute strategy: {impute}")

    # Convert types
    try:
        X = X.astype(float)
    except Exception as e:
        # Try converting non-numeric columns via coercion
        X = X.apply(pd.to_numeric, errors='coerce')
        if X.isnull().any().any():
            raise ValueError("Some feature columns could not be converted to numeric")

    # Convert target to numeric if possible (e.g., 'M'/'B' -> 1/0)
    if y.dtype == object:
        # map common labels
        mapping = {}
        unique = list(pd.unique(y))
        if set(['M','B']).issubset(set(unique)):
            mapping = {'B': 0, 'M': 1}
        else:
            # try to map to 0/1 if exactly two unique
            if len(unique) == 2:
                mapping = {unique[0]: 0, unique[1]: 1}

        if mapping:
            y = y.map(mapping).astype(int)
        else:
            # attempt numeric coercion
            y = pd.to_numeric(y, errors='coerce')
            if y.isnull().any():
                raise ValueError("Target column could not be converted to numeric labels")

    # Ensure y is numeric
    y = y.astype(float)

    # Optional feature selection
    selected_names = list(X.columns)
    if feature_selection:
        method = feature_selection.get('method')
        if method == 'kbest':
            k = feature_selection.get('k', 10)
            selector = SelectKBest(score_func=f_classif, k=min(k, X.shape[1]))
            X_selected = selector.fit_transform(X, y)
            selected_indices = selector.get_support()
            selected_names = [name for name, selected in zip(selected_names, selected_indices) if selected]
            X = pd.DataFrame(X_selected, columns=selected_names)

    # Scale features
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    report["class_distribution"] = dict(pd.Series(y).value_counts().to_dict())
    report['selected_features'] = selected_names

    return X_scaled, y.values, report
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif

# NOTE: older preprocess_data removed - new unified preprocess_data above supports imputation