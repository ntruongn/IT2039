"""Discordance Analysis & Case Study Generation.

Identifies discordant cases where:
1. ESC/EAS Risk Score says "Low" but patient has plaque (model captures this)
2. ESC/EAS Risk Score says "Moderate/High" but patient has no plaque

Connects to Middle Task by showing limitations of SCORE2 alone.
Moved from root discordance_analysis.py; output paths updated to the
standardized results/figures and results/metrics folders.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.size'] = 10

DEFAULT_CSV_PATH = (
    "/home/jupyter-truongnn/MS-2025/FinalProjectIT2039/"
    "clinical_carotid_dataset_v3/carotid_clinical_dataset_300cases.csv"
)


def main():
    df = pd.read_csv(DEFAULT_CSV_PATH)

    print("=" * 80)
    print("DISCORDANCE ANALYSIS")
    print("=" * 80)

    discordant_low = df[
        (df['Baseline_Risk_Category'] == 'Low') &
        (df['Plaque_present'] == 1)
    ]

    discordant_high = df[
        (df['Baseline_Risk_Category'] == 'Moderate') &
        (df['Plaque_present'] == 0)
    ]

    print(f"\nDiscordant Cases (Low Risk but Has Plaque): {len(discordant_low)}")
    print("-" * 80)
    print(discordant_low[['Patient_ID', 'Age', 'Sex', 'Lp(a)_mg_dL', 'LDL_C_mg_dL',
                          'Baseline_Risk_Score', 'Baseline_Risk_Category', 'Plaque_present',
                          'Plaque_echogenicity', 'IMT_mm']].head(10).to_string())

    print(f"\nDiscordant Cases (Moderate Risk but No Plaque): {len(discordant_high)}")
    print("-" * 80)
    if len(discordant_high) > 0:
        print(discordant_high[['Patient_ID', 'Age', 'Sex', 'Lp(a)_mg_dL', 'LDL_C_mg_dL',
                              'Baseline_Risk_Score', 'Baseline_Risk_Category', 'Plaque_present',
                              'Plaque_echogenicity', 'IMT_mm']].head(10).to_string())
    else:
        print("No moderate-risk patients without plaque in this dataset.")

    print("\n" + "=" * 80)
    print("CASE STUDY SELECTION")
    print("=" * 80)

    case = discordant_low.sort_values('Lp(a)_mg_dL', ascending=False).iloc[0]

    print(f"\nSelected Case: {case['Patient_ID']}")
    print(f"  Age: {case['Age']}, Sex: {case['Sex']}")
    print(f"  Lp(a): {case['Lp(a)_mg_dL']} mg/dL")
    print(f"  LDL-C: {case['LDL_C_mg_dL']} mg/dL")
    print(f"  ApoB: {case['ApoB_mg_dL']} mg/dL")
    print(f"  IMT: {case['IMT_mm']} mm")
    print(f"  ESC/EAS Risk Category: {case['Baseline_Risk_Category']}")
    print(f"  ESC/EAS Risk Score: {case['Baseline_Risk_Score']}")
    print(f"  Actual Plaque: {case['Plaque_present']} (Yes)")
    print(f"  Echogenicity: {case['Plaque_echogenicity']}")
    print(f"  Images: {case['Associated_Images']}")

    plt.figure(figsize=(14, 10))

    plt.subplot(2, 3, 1)
    risk_plaque = df.groupby('Baseline_Risk_Category')['Plaque_present'].agg(['count', 'mean'])
    risk_plaque.columns = ['Total', 'Plaque_Rate']
    risk_plaque['Plaque_Rate'] = risk_plaque['Plaque_Rate'] * 100
    bars = plt.bar(risk_plaque.index, risk_plaque['Plaque_Rate'])
    plt.xlabel('Risk Category')
    plt.ylabel('Plaque Prevalence (%)')
    plt.title('ESC/EAS Risk Category vs Actual Plaque Prevalence')
    plt.ylim(0, 100)
    for bar, val in zip(bars, risk_plaque['Plaque_Rate']):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{val:.1f}%', ha='center', va='bottom')

    plt.subplot(2, 3, 2)
    df_melted = df.melt(
        id_vars=['Baseline_Risk_Category', 'Plaque_present'],
        value_vars=['Lp(a)_mg_dL'],
        var_name='Lipid',
        value_name='Value'
    )
    sns.boxplot(data=df_melted, x='Plaque_present', y='Value', hue='Baseline_Risk_Category', ax=plt.gca())
    plt.xlabel('Plaque Present')
    plt.ylabel('Lp(a) (mg/dL)')
    plt.title('Lp(a) by Risk Category and Plaque Status')
    plt.legend(title='Risk Category')

    plt.subplot(2, 3, 3)
    imt_data = df[['Baseline_Risk_Category', 'Plaque_present', 'IMT_mm']].copy()
    imt_data['Risk_Plaque'] = imt_data['Baseline_Risk_Category'] + '_' + imt_data['Plaque_present'].astype(str)
    sns.boxplot(data=imt_data, x='Risk_Plaque', y='IMT_mm')
    plt.xlabel('Risk Category + Plaque Status')
    plt.ylabel('IMT (mm)')
    plt.title('IMT by Risk Category and Plaque Status')
    plt.xticks(rotation=45)

    plt.subplot(2, 3, 4)
    scatter = plt.scatter(df['Lp(a)_mg_dL'], df['IMT_mm'],
                         c=df['Plaque_present'], cmap='RdYlGn', alpha=0.6)
    plt.xlabel('Lp(a) (mg/dL)')
    plt.ylabel('IMT (mm)')
    plt.title('Lp(a) vs IMT by Plaque Status')
    plt.colorbar(scatter, label='Plaque Present')

    plt.subplot(2, 3, 5)
    sns.boxplot(data=df, x='Plaque_present', y='Baseline_Risk_Score')
    plt.xlabel('Plaque Present')
    plt.ylabel('ESC/EAS Risk Score')
    plt.title('Risk Score by Plaque Status')

    plt.subplot(2, 3, 6)
    corr_cols = ['Age', 'Lp(a)_mg_dL', 'ApoB_mg_dL', 'LDL_C_mg_dL',
                'Triglyceride_mg_dL', 'Total_Cholesterol_mg_dL',
                'Non_HDL_mg_dL', 'IMT_mm', 'Baseline_Risk_Score', 'Plaque_present']
    corr_matrix = df[corr_cols].corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdYlBu_r',
                xticklabels=corr_cols, yticklabels=corr_cols)
    plt.title('Feature Correlation Heatmap')

    plt.tight_layout()
    Path('./results/figures').mkdir(parents=True, exist_ok=True)
    plt.savefig('./results/figures/discordance_analysis.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved discordance analysis to results/figures/discordance_analysis.png")
    plt.close()

    case_study = {
        'patient_id': str(case['Patient_ID']),
        'age': int(case['Age']),
        'sex': str(case['Sex']),
        'lpa': float(case['Lp(a)_mg_dL']),
        'ldl_c': float(case['LDL_C_mg_dL']),
        'apob': float(case['ApoB_mg_dL']),
        'imt': float(case['IMT_mm']),
        'risk_category': str(case['Baseline_Risk_Category']),
        'risk_score': float(case['Baseline_Risk_Score']),
        'plaque_present': int(case['Plaque_present']),
        'echogenicity': str(case['Plaque_echogenicity']),
        'images': str(case['Associated_Images'])
    }

    Path('./results/metrics').mkdir(parents=True, exist_ok=True)
    with open('./results/metrics/case_study.json', 'w') as f:
        json.dump(case_study, f, indent=2)
    print("✓ Saved case study to results/metrics/case_study.json")

    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    print(f"\nTotal patients: {len(df)}")
    print(f"Total discordant cases (Low risk + plaque): {len(discordant_low)} ({len(discordant_low)/len(df)*100:.1f}%)")
    print(f"Total discordant cases (Moderate risk + no plaque): {len(discordant_high)} ({len(discordant_high)/len(df)*100:.1f}%)")
    print(f"\nKey insight: {len(discordant_low)} patients ({len(discordant_low)/len(df)*100:.1f}%) are classified as Low Risk by ESC/EAS but still have plaque!")
    print("This demonstrates the LIMITATION of SCORE2 alone and the need for multimodal AI.")

    return df, discordant_low, discordant_high


if __name__ == "__main__":
    main()
