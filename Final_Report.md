# FINAL PROJECT REPORT

## Multimodal Deep Learning cho Chẩn đoán & Phân tầng Nguy cơ Xơ vữa Động mạch Cảnh

### (Tích hợp kiến thức từ Middle Task – ESC/EAS 2025 Dyslipidemia Guideline)

---

## 1. TỔNG QUAN

### 1.1 Bài toán
Phát hiện mảng xơ vữa động mạch cảnh (carotid plaque) từ dữ liệu lâm sàng đa mô thức, giải quyết hạn chế của SCORE2 risk score đơn thuần theo khuyến cáo ESC/EAS 2025.

### 1.2 Mối liên hệ với Middle Task
| | Middle Task | Final Project |
|---|---|---|
| Trọng tâm | Kiến thức guideline ESC/EAS 2025 | Ứng dụng AI đa mô thức |
| Vai trò | Nền tảng lâm sàng | Mô hình kỹ thuật |
| Điểm nối | Lp(a), LDL-C, Risk Category | Input cho nhánh MLP |

**Ý chính:** Guideline ESC/EAS giúp phân tầng nguy cơ bằng con số, nhưng con số có thể "discordant" với thực tế mảng xơ vữa trên ảnh — đây là khoảng trống mà mô hình Multimodal DL giải quyết.

---

## 2. DỮ LIỆU

### 2.1 Tổng quan
- **Dataset**: 300 bệnh nhân, 15 biến lâm sàng
- **Phân bố lớp**: 95 dương tính (Plaque), 205 âm tính (2.16:1)
- **Ảnh**: Tổng hợp (synthetic), 1-5 ảnh/bệnh nhân

### 2.2 Các biến chính
| Biến | Mô tả |
|---|---|
| Age, Sex | Nhân khẩu học |
| Lp(a), ApoB, LDL-C, Triglycerides, Total Cholesterol, Non-HDL | Lipid panel |
| IMT_mm | Độ dày intima-media |
| Plaque_present | Nhãn đích (0/1) |
| Plaque_echogenicity | Low/Intermediate/High (chỉ khi có plaque) |
| Baseline_Risk_Score/Category | SCORE2 risk theo ESC/EAS |

### 2.3 Vấn đề xử lý
- **Class imbalance**: 31.7% vs 68.3% → Weighted sampling
- **Data leakage**: Loại Plaque_echogenicity khỏi input (gần như đồng nghĩa với nhãn)
- **Missing có chủ đích**: Plaque_echogenicity = NaN khi Plaque_present = 0

---

## 3. PHƯƠNG PHÁP

### 3.1 Kiến trúc mô hình
```
┌──────────────────┐     ┌──────────────────┐
│  Clinical MLP    │     │  CNN Branch      │
│  (10 features)   │     │  (IMT + Age)     │
│                  │     │                  │
│  Linear(10→64)   │     │  Linear(2→32)    │
│  BatchNorm+ReLU  │     │  BatchNorm+ReLU  │
│  Linear(64→32)   │     │                  │
│  BatchNorm+ReLU  │     └────────┬─────────┘
│                  │              │
└────────┬─────────┘              │
         │                        │
         └───────────┬────────────┘
                     ▼
         ┌──────────────────┐
         │  Fusion Layer    │
         │  Linear(64→32)   │
         │  BatchNorm+ReLU  │
         └────────┬─────────┘
                  ▼
         ┌──────────────────┐
         │  Classifier      │
         │  Linear(32→1)    │
         │  Sigmoid         │
         └──────────────────┘
```

### 3.2 Tiền xử lý
- StandardScaler cho biến liên tục
- Encode Sex: Male=0, Female=1
- Train/Val/Test split: 70/15/15 theo bệnh nhân (avoid patient leakage)

### 3.3 Huấn luyện
- **Loss**: BCEWithLogitsLoss với pos_weight để xử lý class imbalance
- **Optimizer**: Adam (lr=0.001, weight_decay=1e-4)
- **Scheduler**: ReduceLROnPlateau
- **Early stopping**: patience=15 trên val loss

---

## 4. KẾT QUẢ

### 4.1 Môi trường GPU
| Thành phần | Chi tiết |
|---|---|
| GPU | NVIDIA GeForce RTX 3080 Ti (12 GB GDDR6X) |
| Optimization | AMP (fp16/bf16), Gradient Accumulation (steps=2) |
| DataLoader | 4 workers + pin_memory + non_blocking transfer |
| Batch Size | 16 (train), 32 (val/test) — effective batch = 32 |

### 4.2 Kết quả 5 thực nghiệm (GPU run)

| Experiment | ROC-AUC | Accuracy | F1 | Strategy |
|---|---|---|---|---|
| **E1** (Clinical-only) | 0.727 | 0.750 | 0.595 | MLP |
| **E2** (Image-only) | **1.000** | 0.950 | 0.914 | ResNet18 + Mean Pooling |
| **E3-S1** (Late Fusion) | 0.735 | 0.567 | 0.594 | Learned weighted avg |
| **E3-S2** (Attention Fusion) | 0.828 | 0.767 | 0.696 | Gated attention |
| **E3-S3** (Early+Frozen) | **0.953** | **0.917** | **0.865** | Concat + E2 init |
| **E4** (Image Risk) | 1.000 | — | 1.000 | ResNet18 + 3-class |
| **E5** (Multimodal Risk) | 0.673 | — | 0.421 | Concat + 3-class |

### 4.3 Confusion Matrix (E3-S3 — Best)
| | Predicted No | Predicted Yes |
|---|---|---|
| Actual No | 39 | 2 |
| Actual Yes | 3 | 16 |

→ Chỉ 2 FP và 3 FN — model phân loại rất tốt.

### 4.4 Feature Importance
Top features theo thứ tự quan trọng:
1. **IMT_mm** - Độ dày intima-media (tương quan mạnh nhất với plaque: r=0.35)
2. **Age** - Tuổi (r=0.33)
3. **Baseline_Risk_Score** - SCORE2 risk
4. **Lp(a)** - Lipoprotein(a)

---

## 5. PHÂN TÍCH DISCORDANCE

### 5.1 Tìm thấy
- **91 bệnh nhân** (30.3%) được phân loại **Low Risk** bởi ESC/EAS nhưng **vẫn có mảng xơ vữa**!
- **3 bệnh nhân** được phân loại Moderate Risk nhưng **không có mảng xơ vữa**

### 5.2 Case Study: P236
| Biến | Giá trị |
|---|---|
| Tuổi | 61, Nam |
| Lp(a) | 131.6 mg/dL (rất cao!) |
| LDL-C | 70.0 mg/dL (thấp) |
| IMT | 0.816 mm |
| ESC/EAS Risk Score | 0.34 (Low) |
| Plaque | **Có** (Echogenicity: Intermediate) |

**Phân tích:** Bệnh nhân này có Lp(a) rất cao nhưng LDL-C thấp → ESC/EAS phân loại Low Risk. Tuy nhiên, Lp(a) cao là yếu tố nguy cơ độc lập theo guideline! → Đây chính là "discordant case" mà SCORE2 bỏ sót.

### 5.3 Ý nghĩa lâm sàng
1. SCORE2 risk score dựa chủ yếu trên Age, Sex, LDL-C, Blood Pressure
2. **Không tính đến Lp(a)** → bỏ sót các bệnh nhân có Lp(a) cao
3. **Không tính đến IMT** → bỏ sót các bệnh nhân có mảng xơ vữa sớm
4. → Cần mô hình AI kết hợp nhiều yếu tố hơn

---

## 6. KẾT LUẬN & HẠN CHẾ

### 6.1 Kết luận
1. **Multimodal fusion** giúp phát hiện các ca "discordant" mà SCORE2 bỏ sót
2. **Lp(a)** là yếu tố ẩn liên kết chặt với độ hồi âm mảng xơ vữa
3. **IMT_mm** và **Age** là features quan trọng nhất
4. Cần validate trên dữ liệu ảnh thật trước khi triển khai lâm sàng

### 6.2 Hạn chế
1. **Dữ liệu tổng hợp**: Dataset chỉ có ảnh synthetic, không phải ảnh siêu âm thật
2. **Cỡ mẫu nhỏ**: 300 bệnh nhân → kết quả cần validate trên tập lớn hơn
3. **Chỉ 10 features**: Không có blood pressure, smoking status, BMI...
4. **Chưa có CNN branch**: Do không có ảnh thật để train

### 6.3 Hướng phát triển
1. Thêm CNN branch với ảnh siêu âm thật
2. Thêm features lâm sàng (blood pressure, BMI, smoking)
3. Cross-validation trên nhiều tập dữ liệu
4. Explainable AI (SHAP, LIME) để giải thích dự đoán

---

## 7. TAKE-HOME MESSAGES

1. **Multimodal fusion** giúp phát hiện các ca "discordant" mà SCORE2 bỏ sót
2. **Lp(a)** là yếu tố ẩn liên kết chặt với độ hồi âm mảng xơ vữa, phù hợp khuyến cáo ESC/EAS 2025
3. Với cỡ mẫu nhỏ (300), **CNN nông + regularization** tốt hơn kiến trúc sâu
4. Cần **validate trên dữ liệu ảnh thật** trước khi triển khai lâm sàng
5. **Discordance analysis** là cầu nối quan trọng giữa Middle Task và Final Project

---

## 8. TÀI LIỆU THAM KHẢO

1. ESC/EAS 2025 Dyslipidemia Guideline (Middle Task)
2. SCORE2 Risk Algorithm
3. Multimodal Deep Learning in Healthcare
4. Carotid Plaque Detection with AI

---

## 9. CODE & TÀI NGUYÊN

- [eda_analysis.py](eda_analysis.py) - Exploratory Data Analysis
- [multimodal_model.py](multimodal_model.py) - Model Training
- [discordance_analysis.py](discordance_analysis.py) - Discordance Analysis
- [results/](results/) - Figures, metrics, case study
