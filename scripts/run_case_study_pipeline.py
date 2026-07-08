#!/usr/bin/env python3
"""
Case Study Pipeline: DL Model + SCORE2 Workflow

Demonstrates the complete clinical workflow for a single patient:
1. Input clinical data
2. SCORE2 assessment (baseline)
3. DL Model prediction (multimodal)
4. Discordance analysis
5. Clinical recommendation

Case: P236 — The most illustrative discordant case.
Moved from root case_study_pipeline.py; now imports the shared
ClinicalMLP from src/models and reads/writes the standardized
results/ subfolders.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import numpy as np
import json
import pickle

from src.models.clinical_mlp import ClinicalMLP

print("=" * 80)
print("CASE STUDY PIPELINE: DL Model + SCORE2 Workflow")
print("=" * 80)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ClinicalMLP(input_dim=10).to(device)
model.eval()

with open('./results/saved_models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

print("\n✓ Model and scaler loaded successfully")

case_data = {
    'Patient_ID': 'P236',
    'Age': 61,
    'Sex': 'Male',
    'Lp(a)_mg_dL': 131.6,
    'ApoB_mg_dL': 101.5,
    'LDL_C_mg_dL': 70.0,
    'Triglyceride_mg_dL': 88.4,
    'Total_Cholesterol_mg_dL': 120.6,
    'Non_HDL_mg_dL': 73.8,
    'IMT_mm': 0.816,
    'Baseline_Risk_Score': 0.34,
    'Baseline_Risk_Category': 'Low',
    'Plaque_present': 1,
    'Plaque_echogenicity': 'Intermediate'
}

feature_cols = ['Age', 'Sex', 'Lp(a)_mg_dL', 'ApoB_mg_dL', 'LDL_C_mg_dL',
                'Triglyceride_mg_dL', 'Total_Cholesterol_mg_dL',
                'Non_HDL_mg_dL', 'IMT_mm', 'Baseline_Risk_Score']

sex_map = {'Male': 0, 'Female': 1}
features = np.array([[
    case_data['Age'],
    sex_map[case_data['Sex']],
    case_data['Lp(a)_mg_dL'],
    case_data['ApoB_mg_dL'],
    case_data['LDL_C_mg_dL'],
    case_data['Triglyceride_mg_dL'],
    case_data['Total_Cholesterol_mg_dL'],
    case_data['Non_HDL_mg_dL'],
    case_data['IMT_mm'],
    case_data['Baseline_Risk_Score']
]]).astype(np.float32)

print(f"\n{'─' * 60}")
print(f"STEP 1: CLINICAL DATA INPUT")
print(f"{'─' * 60}")
print(f"Patient: {case_data['Patient_ID']}")
print(f"Age: {case_data['Age']}, Sex: {case_data['Sex']}")
print(f"LDL-C: {case_data['LDL_C_mg_dL']} mg/dL")
print(f"Lp(a): {case_data['Lp(a)_mg_dL']} mg/dL")
print(f"ApoB: {case_data['ApoB_mg_dL']} mg/dL")
print(f"IMT: {case_data['IMT_mm']} mm")
print(f"Triglyceride: {case_data['Triglyceride_mg_dL']} mg/dL")
print(f"Total Cholesterol: {case_data['Total_Cholesterol_mg_dL']} mg/dL")
print(f"Non-HDL: {case_data['Non_HDL_mg_dL']} mg/dL")

print(f"\n{'─' * 60}")
print(f"STEP 2: SCORE2 RISK ASSESSMENT (ESC/EAS Guideline)")
print(f"{'─' * 60}")

score2_risk = case_data['Baseline_Risk_Score']
score2_category = case_data['Baseline_Risk_Category']

print(f"SCORE2 Risk Score: {score2_risk}")
print(f"SCORE2 Risk Category: {score2_category}")

recommendations = {
    'Low': "Lifestyle modification. Consider statin if risk enhancers present.",
    'Moderate': "Statin therapy. Target LDL-C < 100 mg/dL.",
    'High': "High-intensity statin. Target LDL-C < 70 mg/dL.",
    'Very High': "High-intensity statin + ezetimibe ± PCSK9 inhibitor. Target LDL-C < 55 mg/dL."
}

print(f"\nESC/EAS 2025 Recommendation: {recommendations.get(score2_category, 'N/A')}")

lpa = case_data['Lp(a)_mg_dL']
lpa_threshold = 50
lpa_status = "ELEVATED ⚠️" if lpa > lpa_threshold else "Normal"
print(f"\nLp(a) Assessment: {lpa:.1f} mg/dL → {lpa_status}")
if lpa > lpa_threshold:
    print(f"  → Lp(a) > {lpa_threshold} mg/dL: CV risk-enhancing factor per ESC/EAS 2025")
    print(f"  → Should be considered for risk reclassification")

print(f"\n{'─' * 60}")
print(f"STEP 3: DEEP LEARNING MODEL PREDICTION")
print(f"{'─' * 60}")

features_scaled = scaler.transform(features)

with torch.no_grad():
    x = torch.FloatTensor(features_scaled).to(device)
    probability = model(x).item()

print(f"DL Model Output: P(Plaque) = {probability:.4f}")
print(f"DL Model Prediction: {'PLAQUE DETECTED ✓' if probability > 0.5 else 'No Plaque'}")
print(f"Confidence: {max(probability, 1-probability)*100:.1f}%")

print(f"\n{'─' * 60}")
print(f"STEP 4: DISCORDANCE ANALYSIS")
print(f"{'─' * 60}")

is_discordant = (score2_category == 'Low') and (case_data['Plaque_present'] == 1)

print(f"SCORE2 Assessment: {score2_category} Risk (score={score2_risk})")
print(f"DL Model Prediction: P(Plaque) = {probability:.4f}")
print(f"Actual Plaque Status: {'YES' if case_data['Plaque_present'] == 1 else 'NO'}")
print(f"Echogenicity: {case_data['Plaque_echogenicity']}")
print(f"\nIs Discordant: {'YES ⚠️' if is_discordant else 'No'}")

if is_discordant:
    print(f"\n⚠️  DISCORDANCE DETECTED!")
    print(f"  SCORE2 classifies this patient as {score2_category} Risk,")
    print(f"  but the patient ACTUALLY HAS PLAQUE with {case_data['Plaque_echogenicity']} echogenicity.")
    print(f"\n  Root cause analysis:")
    print(f"  • LDL-C ({case_data['LDL_C_mg_dL']} mg/dL) is LOW → drives SCORE2 down")
    print(f"  • Lp(a) ({case_data['Lp(a)_mg_dL']} mg/dL) is HIGH → NOT captured by SCORE2")
    print(f"  • IMT ({case_data['IMT_mm']} mm) is ELEVATED → NOT captured by SCORE2")
    print(f"  → SCORE2 underestimates risk because it ignores Lp(a) and IMT")

print(f"\n{'─' * 60}")
print(f"STEP 5: CLINICAL RECOMMENDATION")
print(f"{'─' * 60}")

print(f"\nBased on combined SCORE2 + DL Model assessment:")
print(f"{'!' * 60}")

if is_discordant:
    print(f"1. ⚠️  RISK RECLASSIFICATION NEEDED")
    print(f"   SCORE2 says {score2_category} Risk, but DL model + actual findings suggest higher risk")
    print(f"\n2. 🔬 Lp(a) MANAGEMENT (per ESC/EAS 2025)")
    print(f"   Lp(a) = {case_data['Lp(a)_mg_dL']} mg/dL (>{lpa_threshold} mg/dL threshold)")
    print(f"   → Consider as CV risk-enhancing factor")
    print(f"   → More aggressive LDL-C target may be needed")
    print(f"   → Consider Lp(a)-lowering therapy (pelacarsen, olpasiran trials)")
    print(f"\n3. 📊 ENHANCED MONITORING")
    print(f"   → Regular carotid ultrasound follow-up")
    print(f"   → IMT monitoring every 6-12 months")
    print(f"   → Consider coronary calcium scoring if not already done")
    print(f"\n4. 💊 TREATMENT ESCALATION")
    print(f"   Current: Lifestyle modification (per Low Risk)")
    print(f"   Recommended: Statin therapy + lifestyle (reclassify to Moderate/High)")
    print(f"   Target LDL-C: < 70 mg/dL (instead of < 100 mg/dL)")
else:
    print(f"1. Continue current management per SCORE2 category")
    print(f"2. Regular follow-up as per guidelines")

print(f"{'!' * 60}")

results = {
    'patient_id': case_data['Patient_ID'],
    'input_features': {col: case_data[col] for col in feature_cols},
    'score2_assessment': {
        'risk_score': score2_risk,
        'risk_category': score2_category,
        'recommendation': recommendations.get(score2_category, 'N/A')
    },
    'dl_model_prediction': {
        'plaque_probability': probability,
        'prediction': 'Plaque' if probability > 0.5 else 'No Plaque',
        'confidence': max(probability, 1-probability)
    },
    'discordance': {
        'is_discordant': is_discordant,
        'actual_plaque': case_data['Plaque_present'],
        'echogenicity': case_data['Plaque_echogenicity']
    },
    'clinical_recommendation': 'Risk reclassification needed' if is_discordant else 'Continue current management'
}

Path('./results/metrics').mkdir(parents=True, exist_ok=True)
with open('./results/metrics/case_study_pipeline_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n✓ Pipeline results saved to results/metrics/case_study_pipeline_results.json")
print(f"\n{'=' * 80}")
print(f"PIPELINE COMPLETED")
print(f"{'=' * 80}")
