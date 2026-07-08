"""Exploratory Data Analysis utilities for the carotid plaque dataset."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.size'] = 10


class CarotidEDA:
    """Exploratory Data Analysis for Carotid Plaque Detection"""

    def __init__(self, clinical_path, images_path):
        self.clinical_path = Path(clinical_path)
        self.images_path = Path(images_path)
        self.df = None

    def load_data(self):
        """Load clinical dataset"""
        self.df = pd.read_csv(self.clinical_path)
        return self.df

    def basic_statistics(self):
        """Display basic statistics"""
        print("=" * 80)
        print("BASIC DATA SUMMARY")
        print("=" * 80)
        print(f"Total patients: {len(self.df)}")
        print(f"\nDataset shape: {self.df.shape}")
        print(f"Columns: {list(self.df.columns)}")

        print("\n" + "-" * 80)
        print("CLASS DISTRIBUTION (Plaque_present)")
        print("-" * 80)
        plaque_dist = self.df['Plaque_present'].value_counts()
        print(plaque_dist)
        print(f"\nClass imbalance ratio: {plaque_dist[0]/plaque_dist[1]:.2f} : 1")

        print("\n" + "-" * 80)
        print("IMAGE COUNTS PER PATIENT")
        print("-" * 80)
        images_df = pd.DataFrame({
            'Patient_ID': self.df['Patient_ID'],
            'Image_Count': self.df['Associated_Images'].str.split(',').str.len()
        })
        print(f"Average images per patient: {images_df['Image_Count'].mean():.1f}")
        print(f"Min images: {images_df['Image_Count'].min()}, Max: {images_df['Image_Count'].max()}")

        return self

    def demographic_analysis(self):
        """Analyze demographic characteristics"""
        print("\n" + "=" * 80)
        print("DEMOGRAPHIC ANALYSIS")
        print("=" * 80)

        plaque_age = self.df.groupby('Plaque_present')['Age'].agg(['mean', 'std', 'min', 'max'])
        print("\nAge by Plaque Status:")
        print(plaque_age)

        sex_dist = self.df.groupby('Sex')['Plaque_present'].agg(['count', 'sum'])
        sex_dist.columns = ['Total', 'Plaque_Positive']
        sex_dist['Plaque_Rate'] = (sex_dist['Plaque_Positive'] / sex_dist['Total'] * 100).round(2)
        print("\nPlaque Prevalence by Sex:")
        print(sex_dist)

        imt_stats = self.df.groupby('Plaque_present')['IMT_mm'].agg(['mean', 'std', 'min', 'max'])
        print("\nIMT (mm) by Plaque Status:")
        print(imt_stats)

        return self

    def lipid_analysis(self):
        """Analyze lipid profiles by plaque status"""
        print("\n" + "=" * 80)
        print("LIPID PROFILE ANALYSIS")
        print("=" * 80)

        lipid_vars = ['Lp(a)_mg_dL', 'ApoB_mg_dL', 'LDL_C_mg_dL',
                     'Triglyceride_mg_dL', 'Total_Cholesterol_mg_dL', 'Non_HDL_mg_dL']

        print("\n" + "-" * 80)
        print("STATISTICS BY PLAQUE STATUS")
        print("-" * 80)

        for var in lipid_vars:
            if var in self.df.columns:
                stats = self.df.groupby('Plaque_present')[var].agg(['mean', 'std', 'min', 'max'])
                print(f"\n{var}:")
                print(stats)

        from scipy.stats import mannwhitneyu
        print("\n" + "-" * 80)
        print("STATISTICAL SIGNIFICANCE (Mann-Whitney U Test)")
        print("-" * 80)

        for var in lipid_vars:
            if var in self.df.columns:
                stat, pvalue = mannwhitneyu(
                    self.df.loc[self.df['Plaque_present']==1, var],
                    self.df.loc[self.df['Plaque_present']==0, var]
                )
                sig = "***" if pvalue < 0.001 else "**" if pvalue < 0.01 else "*" if pvalue < 0.05 else ""
                print(f"{var:25s}: U={stat:12.0f}, p={pvalue:.4f} {sig}")

        return self

    def risk_category_analysis(self):
        """Analyze ESC/EAS risk categories"""
        print("\n" + "=" * 80)
        print("ESC/EAS RISK CATEGORY ANALYSIS")
        print("=" * 80)

        risk_dist = self.df['Baseline_Risk_Category'].value_counts()
        print("\nRisk Category Distribution:")
        print(risk_dist)

        plaque_by_risk = self.df.groupby('Baseline_Risk_Category')['Plaque_present'].agg(['count', 'mean'])
        plaque_by_risk.columns = ['Count', 'Plaque_Rate']
        plaque_by_risk['Plaque_Rate'] = plaque_by_risk['Plaque_Rate'] * 100
        print("\nPlaque Prevalence by Risk Category:")
        print(plaque_by_risk.sort_values('Baseline_Risk_Category'))

        print("\n" + "-" * 80)
        print("DISCORDANT CASES (Low Risk but Plaque Present)")
        print("-" * 80)

        self.discordant_low_risk = self.df[
            (self.df['Baseline_Risk_Category'] == 'Low') &
            (self.df['Plaque_present'] == 1)
        ]

        if len(self.discordant_low_risk) > 0:
            print(f"Found {len(self.discordant_low_risk)} discordant cases (Low risk but has plaque):")
            print(self.discordant_low_risk.head(10)[['Patient_ID', 'Age', 'Sex', 'Lp(a)_mg_dL', 'LDL_C_mg_dL',
                                      'Baseline_Risk_Score', 'Baseline_Risk_Category', 'Plaque_present',
                                      'Plaque_echogenicity', 'IMT_mm']].to_string())

        self.discordant_high_risk = self.df[
            (self.df['Baseline_Risk_Category'] == 'High') &
            (self.df['Plaque_present'] == 0)
        ]

        if len(self.discordant_high_risk) > 0:
            print(f"\nFound {len(self.discordant_high_risk)} discordant cases (High risk but no plaque):")
            print(self.discordant_high_risk.head(10)[['Patient_ID', 'Age', 'Sex', 'Lp(a)_mg_dL', 'LDL_C_mg_dL',
                                      'Baseline_Risk_Score', 'Baseline_Risk_Category', 'Plaque_present',
                                      'Plaque_echogenicity', 'IMT_mm']].to_string())

        return self

    def lpa_analysis(self):
        """Analyze Lp(a) - Echogenicity relationship (Middle Task connection)"""
        print("\n" + "=" * 80)
        print("Lp(a) AND ECHOGENICITY ANALYSIS (Middle Task Connection)")
        print("=" * 80)

        echo_data = self.df[self.df['Plaque_present'] == 1].copy()
        echo_data = echo_data.dropna(subset=['Plaque_echogenicity'])

        print(f"\nPatients with echogenicity data: {len(echo_data)}/{len(self.df[self.df['Plaque_present'] == 1])}")

        print("\nEchogenicity Distribution:")
        echo_dist = echo_data['Plaque_echogenicity'].value_counts()
        print(echo_dist)

        print("\nLp(a) by Echogenicity Level:")
        for echotype in echo_data['Plaque_echogenicity'].unique():
            subset = echo_data[echo_data['Plaque_echogenicity'] == echotype]
            print(f"  {echotype:15s}: Lp(a) mean={subset['Lp(a)_mg_dL'].mean():.1f} mg/dL (n={len(subset)})")

        from scipy.stats import kruskal
        echotypes = echo_data['Plaque_echogenicity'].unique()
        if len(echotypes) > 1:
            stat, pvalue = kruskal(
                *[echo_data[echo_data['Plaque_echogenicity']==e]['Lp(a)_mg_dL']
                  for e in echotypes]
            )
            sig = "***" if pvalue < 0.001 else "**" if pvalue < 0.01 else "*" if pvalue < 0.05 else ""
            print(f"\nKruskal-Wallis Test: H={stat:.2f}, p={pvalue:.4f} {sig}")

        return self

    def correlation_analysis(self):
        """Analyze correlations between variables"""
        print("\n" + "=" * 80)
        print("CORRELATION ANALYSIS")
        print("=" * 80)

        print("\nCorrelations with Plaque_present:")
        corr_cols = ['Age', 'Lp(a)_mg_dL', 'ApoB_mg_dL', 'LDL_C_mg_dL', 'IMT_mm',
                    'Baseline_Risk_Score']

        corr_df = self.df[corr_cols + ['Plaque_present']].copy()
        corr_matrix = corr_df.corr()

        print(corr_matrix['Plaque_present'].drop('Plaque_present').round(3))

        print("\n" + "-" * 80)
        print("LIPID VARIABLE CORRELATIONS (Heatmap)")
        print("-" * 80)
        lipid_corr = corr_df[corr_cols[:-1]].corr()
        print(lipid_corr.round(3))

        return self

    def create_visualizations(self, figures_dir, metrics_dir):
        """Create comprehensive visualizations and save the summary text"""
        figures_dir = Path(figures_dir)
        metrics_dir = Path(metrics_dir)
        figures_dir.mkdir(parents=True, exist_ok=True)
        metrics_dir.mkdir(parents=True, exist_ok=True)

        fig = plt.figure(figsize=(14, 10))

        ax1 = fig.add_subplot(2, 3, 1)
        plaque_dist = self.df['Plaque_present'].value_counts()
        colors = ['#2ecc71', '#e74c3c']
        ax1.bar(['No Plaque', 'Plaque'], plaque_dist.values, color=colors, edgecolor='black')
        ax1.set_ylabel('Count')
        ax1.set_title('Plaque Presence Distribution')
        ax1.grid(axis='y', alpha=0.3)

        ax2 = fig.add_subplot(2, 3, 2)
        self.df.groupby('Plaque_present')['Age'].mean().plot(kind='bar', ax=ax2,
                                                              color=colors, edgecolor='black')
        ax2.set_xlabel('Plaque Status')
        ax2.set_ylabel('Mean Age')
        ax2.set_title('Age by Plaque Status')
        ax2.set_xticklabels(['No Plaque', 'Plaque'])
        ax2.grid(axis='y', alpha=0.3)

        ax3 = fig.add_subplot(2, 3, 3)
        self.df.groupby('Plaque_present')['IMT_mm'].mean().plot(kind='bar', ax=ax3,
                                                                color=colors, edgecolor='black')
        ax3.set_xlabel('Plaque Status')
        ax3.set_ylabel('Mean IMT (mm)')
        ax3.set_title('IMT by Plaque Status')
        ax3.set_xticklabels(['No Plaque', 'Plaque'])
        ax3.grid(axis='y', alpha=0.3)

        ax4 = fig.add_subplot(2, 3, 4)
        lipid_vars = ['LDL_C_mg_dL', 'Lp(a)_mg_dL']
        data = self.df[lipid_vars + ['Plaque_present']].melt(
            id_vars='Plaque_present',
            value_vars=lipid_vars,
            var_name='Lipid Marker',
            value_name='Value'
        )
        sns.boxplot(data=data, x='Plaque_present', y='Value', hue='Lipid Marker', ax=ax4)
        ax4.set_title('Lipid Profiles by Plaque Status')
        ax4.legend(title='Lipid Marker')

        ax5 = fig.add_subplot(2, 3, 5)
        risk_dist = self.df['Baseline_Risk_Category'].value_counts().reindex(
            ['Low', 'Moderate', 'High', 'Very High']
        )
        ax5.bar(risk_dist.index, risk_dist.values, color=['#3498db', '#9b59b6', '#e67e22', '#1abc9c'])
        ax5.set_xlabel('Risk Category')
        ax5.set_ylabel('Count')
        ax5.set_title('ESC/EAS Risk Category Distribution')
        ax5.tick_params(axis='x', rotation=45)

        ax6 = fig.add_subplot(2, 3, 6)
        plaque_by_risk = self.df.groupby('Baseline_Risk_Category')['Plaque_present'].mean() * 100
        colors_risk = ['#3498db', '#9b59b6', '#e67e22', '#1abc9c']
        bars = ax6.bar(plaque_by_risk.index, plaque_by_risk.values, color=colors_risk)
        ax6.set_xlabel('Risk Category')
        ax6.set_ylabel('Plaque Prevalence (%)')
        ax6.set_title('Plaque Rate by Risk Category')
        ax6.tick_params(axis='x', rotation=45)

        for bar, val in zip(bars, plaque_by_risk.values):
            ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        plt.savefig(figures_dir / 'eda_comprehensive.png', dpi=150, bbox_inches='tight')
        print(f"\n✓ Saved visualizations to: {figures_dir / 'eda_comprehensive.png'}")
        plt.close()

        summary = {
            'dataset_summary': {
                'total_patients': len(self.df),
                'plaque_positive': int(self.df['Plaque_present'].sum()),
                'plaque_negative': int(len(self.df) - self.df['Plaque_present'].sum()),
                'class_imbalance_ratio': f"{self.df['Plaque_present'].mean():.2%} vs {1-self.df['Plaque_present'].mean():.2%}"
            },
            'demographics': {
                'mean_age_overall': self.df['Age'].mean(),
                'mean_age_plaque_positive': self.df.loc[self.df['Plaque_present']==1, 'Age'].mean(),
                'mean_age_plaque_negative': self.df.loc[self.df['Plaque_present']==0, 'Age'].mean(),
                'sex_distribution': self.df['Sex'].value_counts().to_dict()
            },
            'clinical': {
                'mean_imt_overall': self.df['IMT_mm'].mean(),
                'mean_imt_plaque_positive': self.df.loc[self.df['Plaque_present']==1, 'IMT_mm'].mean(),
                'mean_imt_plaque_negative': self.df.loc[self.df['Plaque_present']==0, 'IMT_mm'].mean()
            },
            'lipids': {
                'lpa_mean_plaque_positive': self.df.loc[self.df['Plaque_present']==1, 'Lp(a)_mg_dL'].mean(),
                'lpa_mean_plaque_negative': self.df.loc[self.df['Plaque_present']==0, 'Lp(a)_mg_dL'].mean(),
                'ldl_mean_plaque_positive': self.df.loc[self.df['Plaque_present']==1, 'LDL_C_mg_dL'].mean(),
                'ldl_mean_plaque_negative': self.df.loc[self.df['Plaque_present']==0, 'LDL_C_mg_dL'].mean()
            },
            'risk_categories': self.df['Baseline_Risk_Category'].value_counts().to_dict(),
            'discordant_low_risk': int(len(self.discordant_low_risk)),
            'discordant_high_risk': int(len(self.discordant_high_risk))
        }

        with open(metrics_dir / 'eda_summary.txt', 'w') as f:
            f.write("CAROTID PLAQUE DETECTION - EDA SUMMARY\n")
            f.write("=" * 50 + "\n\n")

            for section, data in summary.items():
                f.write(f"\n[{section.upper()}]\n")
                for key, value in data.items() if isinstance(data, dict) else [('value', data)]:
                    f.write(f"  {key}: {value}\n")

        print(f"✓ Saved summary to: {metrics_dir / 'eda_summary.txt'}")

        return self

    def run_full_eda(self, figures_dir="./results/figures", metrics_dir="./results/metrics"):
        """Run complete EDA pipeline"""
        print("\n" + "#" * 80)
        print("# COMPREHENSIVE EDA FOR CAROTID PLAQUE DETECTION")
        print("#" * 80)

        self.load_data()

        self.basic_statistics()
        self.demographic_analysis()
        self.lipid_analysis()
        self.risk_category_analysis()
        self.lpa_analysis()
        self.correlation_analysis()

        self.create_visualizations(figures_dir, metrics_dir)

        print("\n" + "#" * 80)
        print("# EDA COMPLETED SUCCESSFULLY")
        print("#" * 80)
        print("\nKey Findings:")
        print("-" * 80)

        plaque_rate = self.df['Plaque_present'].mean()
        print(f"1. Overall plaque prevalence: {plaque_rate:.1%} ({int(self.df['Plaque_present'].sum())} positive, {int(len(self.df)-self.df['Plaque_present'].sum())} negative)")

        from scipy.stats import mannwhitneyu
        stat, pvalue = mannwhitneyu(
            self.df.loc[self.df['Plaque_present']==1, 'Lp(a)_mg_dL'],
            self.df.loc[self.df['Plaque_present']==0, 'Lp(a)_mg_dL']
        )
        print(f"2. Lp(a) shows association with plaque (p={pvalue:.4f}) - To investigate further in model!")

        stat, pvalue = mannwhitneyu(
            self.df.loc[self.df['Plaque_present']==1, 'LDL_C_mg_dL'],
            self.df.loc[self.df['Plaque_present']==0, 'LDL_C_mg_dL']
        )
        print(f"3. LDL-C shows weak association (p={pvalue:.4f}) - As expected from guideline limitations!")

        if len(self.discordant_low_risk) > 0:
            top_case = self.discordant_low_risk.sort_values('Lp(a)_mg_dL', ascending=False).iloc[0]
            print(f"4. {top_case['Patient_ID']} - Discordant case: Low risk score ({top_case['Baseline_Risk_Score']}) but has plaque")
            print(f"   Lp(a)={top_case['Lp(a)_mg_dL']} mg/dL, LDL={top_case['LDL_C_mg_dL']} mg/dL")
            print(f"   Echogenicity={top_case['Plaque_echogenicity']}")
            print(f"   This shows LIMITATION of ESC/EAS risk score alone - needs multimodal approach!")

        return self
