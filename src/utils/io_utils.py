"""IO helpers: standardized prediction files and JSON metric dumps."""

import json
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd


def save_json(obj: dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def save_predictions_csv(
    path: str,
    patient_ids: Sequence,
    true_labels: Sequence,
    predicted_labels: Sequence,
    predicted_probabilities: Sequence,
    model_name: str,
    fold: int = 0,
    seed: int = 42,
    probability_low: Optional[Sequence] = None,
    probability_intermediate: Optional[Sequence] = None,
    probability_high: Optional[Sequence] = None,
) -> None:
    """Write predictions in the standardized schema (docx Section 14).

    Diagnosis tasks (E1/E2/E3): Patient_ID, True_Label, Predicted_Label,
    Predicted_Probability, Fold, Seed, Model_Name.
    Risk-stratification tasks (E4/E5) additionally include the three
    per-class probability columns.
    """
    data = {
        "Patient_ID": list(patient_ids),
        "True_Label": list(true_labels),
        "Predicted_Label": list(predicted_labels),
        "Predicted_Probability": list(predicted_probabilities),
        "Fold": [fold] * len(patient_ids),
        "Seed": [seed] * len(patient_ids),
        "Model_Name": [model_name] * len(patient_ids),
    }
    if probability_low is not None:
        data["Probability_Low"] = list(probability_low)
        data["Probability_Intermediate"] = list(probability_intermediate)
        data["Probability_High"] = list(probability_high)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(path, index=False)
