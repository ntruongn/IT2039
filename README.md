# Multimodal Deep Learning cho Chẩn đoán và Phân tầng Nguy cơ Xơ vữa Động mạch Cảnh

> **Môn học:** Xử Lý Tín Hiệu Ảnh Y Khoa (IT2039) --- ĐHQG-HCM / UIT, 2026

Dự án sử dụng **Multimodal Deep Learning** để (1) chẩn đoán mảng xơ vữa động mạch cảnh và (2) phân tầng nguy cơ dựa trên echogenicity, tích hợp kiến thức từ khuyến cáo **ESC/EAS 2025**.

## Thành viên nhóm

| Tên | MSSV |
|---|---|
| Nguyễn Ngọc Trưởng | 250101071 |
| Trần Khoa | 250104010 |
| Phạm Khôi Nguyên | 250104017 |
| Trần Thị Kim Sương | 250104052 |
| Lê Thị Thanh Vân | 250201100 |

## Kết quả chính

| Thực nghiệm | Task | ROC-AUC | Accuracy | F1 |
|---|---|---|---|---|
| **E1** (Clinical-only) | Diagnosis | 0.727 | 0.750 | 0.595 |
| **E2** (Image-only) | Diagnosis | **1.000** | 0.950 | **0.914** |
| **E3-S3** (Multimodal Early+Pretrained) | Diagnosis | 0.953 | 0.917 | 0.865 |
| **E4** (Image-based) | Risk Stratification | 1.000 | --- | 1.000 |
| **E5** (Multimodal) | Risk Stratification | 0.673 | --- | 0.421 |

## Cấu trúc

```
FinalProjectIT2039/
├── README.md                          # File này
├── Paper_Report.md                    # Paper báo cáo chi tiết (Markdown)
├── Final_Report.md                    # Báo cáo tổng kết
├── Final_Project_Workflow.md          # Workflow chi tiết
├── Experiment Outline_Task.docx       # Đặc tả 5 experiments
├── Task/                              # Yêu cầu đề bài
│
├── latex_report/                      # Báo cáo LaTeX (UIT template)
│   ├── main.tex                       # File chính
│   ├── uit-thesis.sty                 # Style UIT
│   ├── references.bib                 # 30 references
│   ├── chapters/                      # 6 chương
│   ├── misc/                          # Bìa, abstract, lời cảm ơn
│   ├── appendix/                      # Phụ lục
│   └── images/                        # 15 figures
│
├── clinical_carotid_dataset_v3/       # Dataset (300 patients)
│   ├── carotid_clinical_dataset_300cases.csv
│   └── CAROTID_IMAGES/                # 680 ảnh siêu âm
│
├── configs/                           # Config YAML cho từng experiment
├── src/                               # Source code
│   ├── data_loader/                   # Clinical + Image datasets
│   ├── models/                        # ClinicalMLP, ImageCNN, Fusion models
│   ├── train/                         # train_e1..e5.py
│   ├── evaluate/                      # Metrics + discordance analysis
│   └── utils/                         # Seed, IO helpers
├── scripts/                           # EDA, case study pipeline
│
└── results/                           # Kết quả
    ├── metrics/                       # *.json
    ├── predictions/                   # *.csv
    ├── figures/                       # *.png
    ├── logs/                          # Training logs
    └── saved_models/                  # *.pt checkpoints
```

## Môi trường

| Thành phần | Chi tiết |
|---|---|
| GPU | NVIDIA GeForce RTX 3080 Ti (12 GB) |
| Framework | PyTorch 2.x, torchvision, scikit-learn |
| Optimization | AMP, Gradient Accumulation, Multi-worker DataLoader |
| OS | Ubuntu 22.04 LTS (Linux 6.8) |

## Chạy code

```bash
# Train từng experiment
python src/train/train_e1_clinical.py
python src/train/train_e2_image.py
python src/train/train_e3_multimodal.py
python src/train/train_e4_image_risk.py
python src/train/train_e5_multimodal_risk.py

# EDA
python scripts/run_eda.py

# Discordance Analysis
python src/evaluate/discordance_analysis.py

# Case Study Pipeline
python scripts/run_case_study_pipeline.py
```

## Compile LaTeX

```bash
cd latex_report
xelatex main.tex && biber main && xelatex main.tex && xelatex main.tex
```

## References

- [ESC/EAS 2025 Guidelines](https://www.escardio.org/guidelines)
- [UK Biobank Carotid Plaque DL](https://www.medrxiv.org/content/10.1101/2024.10.17.24315675v1)
- [WHO CVD Facts](https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds))
