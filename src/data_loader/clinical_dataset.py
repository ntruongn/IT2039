"""Clinical tabular dataset loading, encoding, scaling, and patient-level split
(Experiment E1). Factored out of the original multimodal_model.py.
"""

import pickle
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    'Age', 'Sex', 'Lp(a)_mg_dL', 'ApoB_mg_dL', 'LDL_C_mg_dL',
    'Triglyceride_mg_dL', 'Total_Cholesterol_mg_dL',
    'Non_HDL_mg_dL', 'IMT_mm', 'Baseline_Risk_Score',
]

DEFAULT_CSV_PATH = (
    "/home/jupyter-truongnn/MS-2025/FinalProjectIT2039/"
    "clinical_carotid_dataset_v3/carotid_clinical_dataset_300cases.csv"
)


def load_clinical_dataset(
    csv_path: str = DEFAULT_CSV_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    scaler_save_path: str = "./results/saved_models/scaler.pkl",
):
    """Load the clinical CSV, encode Sex, scale features, and do a
    patient-level stratified train/test split (avoids patient leakage
    since each row already corresponds to one unique Patient_ID).

    Returns: X_train, X_test, y_train, y_test, patient_ids_train,
    patient_ids_test, scaler, feature_cols
    """
    import pandas as pd

    df = pd.read_csv(csv_path)

    feature_cols = FEATURE_COLS.copy()
    df['Sex_encoded'] = df['Sex'].map({'Male': 0, 'Female': 1})
    feature_cols[1] = 'Sex_encoded'

    X = df[feature_cols].values
    y = df['Plaque_present'].values.astype(int)
    patient_ids = df['Patient_ID'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=test_size, random_state=random_state, stratify=y
    )

    Path(scaler_save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(scaler_save_path, 'wb') as f:
        pickle.dump(scaler, f)

    return (
        X_scaled[train_idx], X_scaled[test_idx],
        y[train_idx], y[test_idx],
        patient_ids[train_idx], patient_ids[test_idx],
        scaler, feature_cols,
    )


def load_risk_stratification_dataset(
    csv_path: str = DEFAULT_CSV_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Load clinical data for risk stratification (E4/E5).

    Uses only plaque-positive patients (95 samples) where echogenicity is available.
    Maps Plaque_echogenicity to class indices: Low=0, Intermediate=1, High=2.
    Returns stratified train/test split by echogenicity class.
    """
    import pandas as pd

    df = pd.read_csv(csv_path)

    df_plaque = df[df['Plaque_present'] == 1].copy()
    df_plaque = df_plaque.dropna(subset=['Plaque_echogenicity'])

    echo_map = {'Low': 0, 'Intermediate': 1, 'High': 2}
    df_plaque['Echogenicity_Class'] = df_plaque['Plaque_echogenicity'].map(echo_map)

    feature_cols = FEATURE_COLS.copy()
    df_plaque['Sex_encoded'] = df_plaque['Sex'].map({'Male': 0, 'Female': 1})
    feature_cols[1] = 'Sex_encoded'

    X = df_plaque[feature_cols].values
    y = df_plaque['Echogenicity_Class'].values.astype(int)
    patient_ids = df_plaque['Patient_ID'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=test_size, random_state=random_state, stratify=y
    )

    return (
        X_scaled[train_idx], X_scaled[test_idx],
        y[train_idx], y[test_idx],
        patient_ids[train_idx], patient_ids[test_idx],
        scaler, feature_cols,
    )
