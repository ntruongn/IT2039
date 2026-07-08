#!/usr/bin/env python3
"""Generate comprehensive paper figures from experiment results."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix
import json

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 11

# Load results
results_dir = Path("./results")
metrics_dir = results_dir / "metrics"
predictions_dir = results_dir / "predictions"
figures_dir = results_dir / "figures"

figures_dir.mkdir(exist_ok=True)

# Load CSV predictions
e1_pred = pd.read_csv(predictions_dir / "e1_clinical_predictions.csv")
e2_pred = pd.read_csv(predictions_dir / "e2_image_predictions.csv")
e3_pred = pd.read_csv(predictions_dir / "e3_multimodal_predictions.csv")
e4_pred = pd.read_csv(predictions_dir / "e4_image_risk_predictions.csv")
e5_pred = pd.read_csv(predictions_dir / "e5_multimodal_risk_predictions.csv")

# Load metrics JSON
with open(metrics_dir / "final_metrics.json") as f:
    e1_metrics = json.load(f)["metrics"]
with open(metrics_dir / "e2_metrics.json") as f:
    e2_metrics = json.load(f)["metrics"]
with open(metrics_dir / "e3_metrics.json") as f:
    e3_metrics = json.load(f)["metrics"]
with open(metrics_dir / "e4_metrics.json") as f:
    e4_metrics = json.load(f)["metrics"]
with open(metrics_dir / "e5_metrics.json") as f:
    e5_metrics = json.load(f)["metrics"]

print("=" * 80)
print("GENERATING PAPER FIGURES")
print("=" * 80)

# =====================================================================
# FIGURE 1: ROC Curves Comparison (Diagnosis: E1, E2, E3)
# =====================================================================
fig, ax = plt.subplots(1, 1, figsize=(8, 6))

fpr1, tpr1, _ = roc_curve(e1_pred['True_Label'], e1_pred['Predicted_Probability'])
fpr2, tpr2, _ = roc_curve(e2_pred['True_Label'], e2_pred['Predicted_Probability'])
fpr3, tpr3, _ = roc_curve(e3_pred['True_Label'], e3_pred['Predicted_Probability'])

auc1 = auc(fpr1, tpr1)
auc2 = auc(fpr2, tpr2)
auc3 = auc(fpr3, tpr3)

ax.plot(fpr1, tpr1, label=f'E1 Clinical (AUC={auc1:.3f})', linewidth=2.5, color='#2E86AB')
ax.plot(fpr2, tpr2, label=f'E2 Image (AUC={auc2:.3f})', linewidth=2.5, color='#A23B72')
ax.plot(fpr3, tpr3, label=f'E3 Multimodal (AUC={auc3:.3f})', linewidth=2.5, color='#F18F01')
ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')

ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
ax.set_title('ROC Curves: Plaque Detection (E1 vs E2 vs E3)', fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(figures_dir / "figure_1_roc_curves_diagnosis.png", dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 1: ROC curves (diagnosis)")

# =====================================================================
# FIGURE 2: Metrics Comparison Bar Chart (Diagnosis)
# =====================================================================
fig, axes = plt.subplots(1, 5, figsize=(16, 4))

models = ['E1\nClinical', 'E2\nImage', 'E3\nMultimodal']
metrics_names = ['ROC-AUC', 'Accuracy', 'Precision', 'Recall', 'F1']
colors = ['#2E86AB', '#A23B72', '#F18F01']

metric_values = [
    [e1_metrics['roc_auc'], e2_metrics['roc_auc'], e3_metrics['roc_auc']],
    [e1_metrics['accuracy'], e2_metrics['accuracy'], e3_metrics['accuracy']],
    [e1_metrics['precision'], e2_metrics['precision'], e3_metrics['precision']],
    [e1_metrics['recall'], e2_metrics['recall'], e3_metrics['recall']],
    [e1_metrics['f1'], e2_metrics['f1'], e3_metrics['f1']],
]

for i, (ax, metric_name, values) in enumerate(zip(axes, metrics_names, metric_values)):
    bars = ax.bar(models, values, color=colors, edgecolor='black', linewidth=1.5)
    ax.set_ylabel(metric_name, fontsize=11, fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

fig.suptitle('Diagnosis Performance Metrics (E1, E2, E3)', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(figures_dir / "figure_2_metrics_diagnosis.png", dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 2: Metrics comparison (diagnosis)")

# =====================================================================
# FIGURE 3: Confusion Matrices (E1 and E3)
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# E1
cm1 = confusion_matrix(e1_pred['True_Label'], e1_pred['Predicted_Label'])
sns.heatmap(cm1, annot=True, fmt='d', cmap='Blues', ax=axes[0], cbar=False,
            xticklabels=['No Plaque', 'Plaque'], yticklabels=['No Plaque', 'Plaque'])
axes[0].set_title(f'E1 (Clinical-only)\nAccuracy: {e1_metrics["accuracy"]:.3f}', fontweight='bold')
axes[0].set_ylabel('True Label')
axes[0].set_xlabel('Predicted Label')

# E3
cm3 = confusion_matrix(e3_pred['True_Label'], e3_pred['Predicted_Label'])
sns.heatmap(cm3, annot=True, fmt='d', cmap='Oranges', ax=axes[1], cbar=False,
            xticklabels=['No Plaque', 'Plaque'], yticklabels=['No Plaque', 'Plaque'])
axes[1].set_title(f'E3-S3 (Multimodal Early+Frozen)\nAccuracy: {e3_metrics["accuracy"]:.3f}', fontweight='bold')
axes[1].set_ylabel('True Label')
axes[1].set_xlabel('Predicted Label')

fig.suptitle('Confusion Matrices: Diagnosis Task', fontsize=13, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig(figures_dir / "figure_3_confusion_matrices.png", dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 3: Confusion matrices")

# =====================================================================
# FIGURE 4: Risk Stratification Metrics (E4 vs E5)
# =====================================================================
fig, ax = plt.subplots(figsize=(9, 5))

models_risk = ['E4\n(Image-based)', 'E5\n(Multimodal)']
metrics_risk = ['Macro F1', 'Weighted F1', 'OvR ROC-AUC']
colors_risk = ['#06A77D', '#D62839']

metric_values_risk = [
    [e4_metrics['f1_macro'], e5_metrics['f1_macro']],
    [e4_metrics['f1_weighted'], e5_metrics['f1_weighted']],
    [e4_metrics['roc_auc_ovr'], e5_metrics['roc_auc_ovr']],
]

x = np.arange(len(models_risk))
width = 0.25

for i, (metric_name, values) in enumerate(zip(metrics_risk, metric_values_risk)):
    offset = (i - 1) * width
    bars = ax.bar(x + offset, values, width, label=metric_name, edgecolor='black', linewidth=1.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_ylabel('Score', fontsize=12, fontweight='bold')
ax.set_ylim(0, 1.15)
ax.set_xticks(x)
ax.set_xticklabels(models_risk, fontsize=11)
ax.legend(fontsize=11, loc='upper left')
ax.grid(axis='y', alpha=0.3)
ax.set_title('Risk Stratification Metrics (E4 vs E5, 95 samples)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(figures_dir / "figure_4_risk_stratification.png", dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 4: Risk stratification metrics")

# =====================================================================
# FIGURE 5: Discordance Analysis Summary
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Discordance pie chart
discordance_data = [91, 209]  # 91 Low Risk + Plaque, 209 others
labels_discord = ['Low Risk +\nPlaque\n(91, 30.3%)', 'Others\n(209, 69.7%)']
colors_discord = ['#E63946', '#457B9D']
ax1.pie(discordance_data, labels=labels_discord, colors=colors_discord, autopct='',
        startangle=90, textprops={'fontsize': 11, 'fontweight': 'bold'}, explode=(0.05, 0))
ax1.set_title('Discordance: SCORE2 "Low Risk" but Has Plaque\n(300 patients)',
              fontweight='bold', fontsize=12)

# Risk category distribution
risk_categories = ['Low\n(293)', 'Moderate\n(7)']
risk_counts = [293, 7]
bars = ax2.bar(risk_categories, risk_counts, color=['#3498DB', '#E74C3C'],
               edgecolor='black', linewidth=1.5, width=0.6)
for bar, val in zip(bars, risk_counts):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
             f'{val}', ha='center', va='bottom', fontsize=12, fontweight='bold')
ax2.set_ylabel('Number of Patients', fontsize=12, fontweight='bold')
ax2.set_ylim(0, 320)
ax2.set_title('SCORE2 Risk Category Distribution\n(Baseline Risk Score)',
              fontweight='bold', fontsize=12)
ax2.grid(axis='y', alpha=0.3)

fig.suptitle('Discordance Analysis: ESC/EAS SCORE2 Limitations',
             fontsize=13, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig(figures_dir / "figure_5_discordance_analysis.png", dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 5: Discordance analysis")

# =====================================================================
# FIGURE 6: Experiment Architecture Comparison
# =====================================================================
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.patch.set_facecolor('white')

# Remove axes for cleaner look
for ax in axes.flat:
    ax.axis('off')

# E1 Clinical
ax = axes[0, 0]
ax.text(0.5, 0.8, 'E1: Clinical-only', ha='center', fontsize=11, fontweight='bold')
ax.text(0.5, 0.6, '10 features\n↓\nMLP(64→32)\n↓\nSigmoid', ha='center', fontsize=10,
        bbox=dict(boxstyle='round', facecolor='#2E86AB', alpha=0.3))
ax.text(0.5, 0.05, f'ROC-AUC: {e1_metrics["roc_auc"]:.3f}', ha='center', fontsize=10, fontweight='bold', color='#2E86AB')

# E2 Image
ax = axes[0, 1]
ax.text(0.5, 0.8, 'E2: Image-only', ha='center', fontsize=11, fontweight='bold')
ax.text(0.5, 0.6, 'Images (5/patient)\n↓\nResNet18\n↓\nMean pooling\n↓\nSigmoid', ha='center', fontsize=10,
        bbox=dict(boxstyle='round', facecolor='#A23B72', alpha=0.3))
ax.text(0.5, 0.05, f'ROC-AUC: {e2_metrics["roc_auc"]:.3f}', ha='center', fontsize=10, fontweight='bold', color='#A23B72')

# E3 Multimodal
ax = axes[0, 2]
e3_strategy = e3_metrics.get('strategy', 'S3_EarlyFusionPretrained')
ax.text(0.5, 0.85, f'E3: {e3_strategy}', ha='center', fontsize=10, fontweight='bold')
ax.text(0.5, 0.6, 'Clinical (32d) +\nImage (128d)\n↓\nConcat (160d)\n↓\nClassifier', ha='center', fontsize=9,
        bbox=dict(boxstyle='round', facecolor='#F18F01', alpha=0.3))
ax.text(0.5, 0.05, f'ROC-AUC: {e3_metrics["roc_auc"]:.3f}', ha='center', fontsize=10, fontweight='bold', color='#F18F01')

# E4 Risk
ax = axes[1, 0]
ax.text(0.5, 0.8, 'E4: Image Risk', ha='center', fontsize=11, fontweight='bold')
ax.text(0.5, 0.6, 'Images (95 patients)\n↓\nResNet18\n↓\n3-class Head', ha='center', fontsize=10,
        bbox=dict(boxstyle='round', facecolor='#06A77D', alpha=0.3))
ax.text(0.5, 0.05, 'Macro F1: 1.000', ha='center', fontsize=10, fontweight='bold', color='#06A77D')

# E5 Risk
ax = axes[1, 1]
ax.text(0.5, 0.8, 'E5: Multimodal Risk', ha='center', fontsize=11, fontweight='bold')
ax.text(0.5, 0.6, 'Clinical + Image\n↓\nConcat (160d)\n↓\n3-class Head', ha='center', fontsize=10,
        bbox=dict(boxstyle='round', facecolor='#D62839', alpha=0.3))
ax.text(0.5, 0.05, f'Macro F1: {e5_metrics["f1_macro"]:.3f}', ha='center', fontsize=10, fontweight='bold', color='#D62839')

# Legend
ax = axes[1, 2]
ax.text(0.5, 0.7, 'Task Breakdown', ha='center', fontsize=12, fontweight='bold')
ax.text(0.05, 0.5, '• Diagnosis: E1, E2, E3\n  (Binary: Plaque_present)\n  300 patients\n\n• Risk Stratification: E4, E5\n  (3-class: Echogenicity)\n  95 plaque-positive', ha='left', fontsize=10,
        bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.2))

fig.suptitle('Experiment Architecture Overview', fontsize=14, fontweight='bold', y=0.98)
plt.tight_layout()
plt.savefig(figures_dir / "figure_6_architecture_overview.png", dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 6: Architecture overview")

# =====================================================================
# Summary
# =====================================================================
print("\n" + "=" * 80)
print("FIGURE GENERATION COMPLETE")
print("=" * 80)
print("\nGenerated figures:")
print("  1. figure_1_roc_curves_diagnosis.png — ROC curves (E1, E2, E3)")
print("  2. figure_2_metrics_diagnosis.png — Metrics comparison (diagnosis)")
print("  3. figure_3_confusion_matrices.png — Confusion matrices (E1, E3)")
print("  4. figure_4_risk_stratification.png — Risk stratification metrics (E4, E5)")
print("  5. figure_5_discordance_analysis.png — Discordance findings")
print("  6. figure_6_architecture_overview.png — Experiment architecture")
print(f"\nAll figures saved to: {figures_dir}")
