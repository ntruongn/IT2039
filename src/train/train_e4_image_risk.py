#!/usr/bin/env python3
"""Train Experiment E4 — Image-based Risk Stratification.

Optimized:
- Label smoothing for 3-class cross entropy
- Data augmentation
- AdamW + CosineAnnealingLR
- Gradient clipping
- Freeze backbone → fine-tune
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import f1_score

from src.models.image_cnn import ImageEncoder
from src.models.risk_head import RiskStratificationHead
from src.data_loader.clinical_dataset import load_risk_stratification_dataset
from src.data_loader.image_dataset import CarotidImageDataset, TRAIN_TRANSFORM, VAL_TEST_TRANSFORM
from src.evaluate.evaluate_risk_stratification import compute_risk_stratification_metrics
from src.utils.io_utils import save_json, save_predictions_csv
from src.utils.seed import set_seed

SEED = 42
MODEL_NAME = "ImageRiskClassifier_E4"


def main():
    set_seed(SEED)

    print("=" * 80)
    print("EXPERIMENT E4: IMAGE-BASED RISK STRATIFICATION")
    print("=" * 80)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    (X_train, X_test, y_train, y_test,
     ids_train, ids_test, scaler, feature_cols) = load_risk_stratification_dataset(random_state=SEED)

    print(f"\nTrain size: {len(y_train)}, Test size: {len(y_test)}")
    print(f"Train class distribution: {np.bincount(y_train)}")
    print(f"Test class distribution: {np.bincount(y_test)}")

    train_dataset = CarotidImageDataset(ids_train, y_train, transform=TRAIN_TRANSFORM)
    test_dataset = CarotidImageDataset(ids_test, y_test, transform=VAL_TEST_TRANSFORM)

    n_train = len(train_dataset)
    train_size = int(0.8 * n_train)
    train_sub = Subset(train_dataset, np.arange(train_size))
    val_sub = Subset(train_dataset, np.arange(train_size, n_train))

    train_loader = DataLoader(train_sub, batch_size=4, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_sub, batch_size=8, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

    class ImageRiskModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.image_encoder = ImageEncoder(embedding_dim=128)
            self.risk_head = RiskStratificationHead(embedding_dim=128, num_classes=3)
        def forward(self, x_image):
            image_features = self.image_encoder(x_image)
            return self.risk_head(image_features)

    model = ImageRiskModel().to(device)
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Freeze backbone initially
    for param in model.image_encoder.backbone.parameters():
        param.requires_grad = False

    # Label smoothing + class weights
    class_counts = np.bincount(y_train)
    class_weights = 1.0 / (class_counts + 1e-6)
    class_weights = class_weights / class_weights.sum() * len(class_counts)
    criterion = nn.CrossEntropyLoss(
        weight=torch.FloatTensor(class_weights).to(device),
        label_smoothing=0.1,
    )

    trainable_params = [p for n, p in model.named_parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=1e-3, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60, eta_min=1e-5)

    best_val_f1 = 0.0
    patience_counter = 0
    best_model_state = None
    history = {'train_loss': [], 'val_loss': [], 'train_f1': [], 'val_f1': []}

    # Phase 1
    print("\n--- Phase 1: Training head (backbone frozen) ---")
    for epoch in range(50):
        model.train()
        train_loss, train_preds, train_labels = 0.0, [], []
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
            train_preds.extend(logits.argmax(dim=1).detach().cpu().numpy())
            train_labels.extend(y_batch.cpu().numpy())

        train_loss /= max(len(train_loader), 1)
        train_f1 = f1_score(train_labels, train_preds, average='macro', zero_division=0)

        model.eval()
        val_loss, val_preds, val_labels = 0.0, [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                val_loss += loss.item()
                val_preds.extend(logits.argmax(dim=1).detach().cpu().numpy())
                val_labels.extend(y_batch.cpu().numpy())

        val_loss /= max(len(val_loader), 1)
        val_f1 = f1_score(val_labels, val_preds, average='macro', zero_division=0)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_f1'].append(train_f1)
        history['val_f1'].append(val_f1)

        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/50 | Train Loss: {train_loss:.4f} | Train F1: {train_f1:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Val F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= 20:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

    # Phase 2: Fine-tune backbone
    print("\n--- Phase 2: Fine-tuning backbone (low LR) ---")
    for param in model.image_encoder.backbone.parameters():
        param.requires_grad = True

    optimizer = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-6)

    for epoch in range(50):
        model.train()
        train_loss, train_preds, train_labels = 0.0, [], []
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
            train_preds.extend(logits.argmax(dim=1).detach().cpu().numpy())
            train_labels.extend(y_batch.cpu().numpy())

        train_loss /= max(len(train_loader), 1)
        train_f1 = f1_score(train_labels, train_preds, average='macro', zero_division=0)

        model.eval()
        val_loss, val_preds, val_labels = 0.0, [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                val_loss += loss.item()
                val_preds.extend(logits.argmax(dim=1).detach().cpu().numpy())
                val_labels.extend(y_batch.cpu().numpy())

        val_loss /= max(len(val_loader), 1)
        val_f1 = f1_score(val_labels, val_preds, average='macro', zero_division=0)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_f1'].append(train_f1)
        history['val_f1'].append(val_f1)

        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"FT Epoch {epoch+1}/50 | Train Loss: {train_loss:.4f} | Train F1: {train_f1:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Val F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= 20:
                print(f"\nEarly stopping at FT epoch {epoch+1}")
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        Path("./results/saved_models").mkdir(parents=True, exist_ok=True)
        torch.save(best_model_state, "./results/saved_models/image_risk_e4.pt")

    # === EVALUATION ===
    print("\n" + "=" * 80)
    print("EVALUATION ON TEST SET")
    print("=" * 80)

    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch)
            all_logits.extend(torch.softmax(logits, dim=1).detach().cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())

    all_logits = np.array(all_logits)
    all_labels = np.array(all_labels)

    metrics = compute_risk_stratification_metrics(all_labels, all_logits)

    print(f"\nImage Risk Stratification (E4) Metrics:")
    print(f"  Macro F1:     {metrics['f1_macro']:.4f}")
    print(f"  Weighted F1:  {metrics['f1_weighted']:.4f}")
    print(f"  OvR ROC-AUC:  {metrics['roc_auc_ovr']:.4f}")

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Training Loss'); plt.legend(); plt.grid(alpha=0.3)
    plt.subplot(1, 2, 2)
    plt.plot(history['train_f1'], label='Train F1')
    plt.plot(history['val_f1'], label='Val F1')
    plt.xlabel('Epoch'); plt.ylabel('F1 (macro)'); plt.title('F1 Over Training'); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('./results/figures/training_results_e4.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n✓ Saved training_results_e4.png to results/figures/")

    save_json({
        'metrics': {k: float(v) for k, v in metrics.items()},
        'class_distribution': {
            'train': {0: int(np.sum(y_train == 0)), 1: int(np.sum(y_train == 1)), 2: int(np.sum(y_train == 2))},
            'test': {0: int(np.sum(y_test == 0)), 1: int(np.sum(y_test == 1)), 2: int(np.sum(y_test == 2))},
        }
    }, './results/metrics/e4_metrics.json')
    print("✓ Saved e4_metrics.json to results/metrics/")

    predicted_labels = all_logits.argmax(axis=1)
    save_predictions_csv(
        path='./results/predictions/e4_image_risk_predictions.csv',
        patient_ids=ids_test,
        true_labels=all_labels,
        predicted_labels=predicted_labels,
        predicted_probabilities=all_logits.max(axis=1),
        model_name=MODEL_NAME,
        seed=SEED,
        probability_low=all_logits[:, 0],
        probability_intermediate=all_logits[:, 1],
        probability_high=all_logits[:, 2],
    )
    print("✓ Saved standardized predictions to results/predictions/e4_image_risk_predictions.csv")

    print("\n" + "=" * 80)
    print("E4 TRAINING COMPLETED")
    print("=" * 80)

    return model, history


if __name__ == "__main__":
    main()
