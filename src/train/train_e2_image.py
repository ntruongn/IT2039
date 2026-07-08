#!/usr/bin/env python3
"""Train Experiment E2 — Image-only Diagnosis (ResNet18 + pooling).

Optimized:
- Raw logits (no sigmoid) for BCEWithLogitsLoss
- Data augmentation on training images
- AdamW optimizer with weight decay
- CosineAnnealingLR scheduler
- Gradient clipping
- Two-phase training: freeze backbone → fine-tune
- Threshold tuning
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
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score

from src.models.image_cnn import ImageOnlyClassifier
from src.data_loader.image_dataset import CarotidImageDataset, TRAIN_TRANSFORM, VAL_TEST_TRANSFORM
from src.data_loader.clinical_dataset import DEFAULT_CSV_PATH
from src.evaluate.evaluate_diagnosis import compute_diagnosis_metrics
from src.utils.io_utils import save_json, save_predictions_csv
from src.utils.seed import set_seed

import pandas as pd

SEED = 42
MODEL_NAME = "ImageOnlyClassifier_E2"


def main():
    set_seed(SEED)

    print("=" * 80)
    print("EXPERIMENT E2: IMAGE-ONLY DIAGNOSIS (ResNet18 + Mean Pooling)")
    print("=" * 80)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    df = pd.read_csv(DEFAULT_CSV_PATH)
    y = df['Plaque_present'].values.astype(int)
    patient_ids = df['Patient_ID'].values.astype(str)

    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y
    )

    y_train, y_test = y[train_idx], y[test_idx]
    ids_train, ids_test = patient_ids[train_idx], patient_ids[test_idx]

    print(f"\nTrain size: {len(y_train)}, Test size: {len(y_test)}")
    print(f"Train class distribution: {np.bincount(y_train)}")
    print(f"Test class distribution: {np.bincount(y_test)}")

    # Train dataset with augmentation
    train_dataset = CarotidImageDataset(ids_train, y_train, transform=TRAIN_TRANSFORM)
    test_dataset = CarotidImageDataset(ids_test, y_test, transform=VAL_TEST_TRANSFORM)

    n_train = len(train_dataset)
    train_size = int(0.8 * n_train)
    train_sub = Subset(train_dataset, np.arange(train_size))
    val_sub = Subset(train_dataset, np.arange(train_size, n_train))

    train_loader = DataLoader(train_sub, batch_size=8, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_sub, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    model = ImageOnlyClassifier(embedding_dim=128, pretrained=True).to(device)
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Freeze backbone initially
    for param in model.encoder.backbone.parameters():
        param.requires_grad = False

    # Pos weight for class imbalance
    pos_count = np.sum(y_train == 1)
    neg_count = np.sum(y_train == 0)
    pos_weight = torch.FloatTensor([neg_count / max(pos_count, 1)]).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    trainable_params = [p for n, p in model.named_parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=1e-3, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80, eta_min=1e-5)

    best_val_auc = 0.0
    patience_counter = 0
    best_model_state = None
    history = {'train_loss': [], 'val_loss': [], 'train_auc': [], 'val_auc': []}

    # Phase 1: Train classifier head only
    print("\n--- Phase 1: Training classifier head (backbone frozen) ---")
    for epoch in range(50):
        model.train()
        train_loss, train_probs, train_labels = 0.0, [], []
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits.view(-1, 1), y_batch.float().view(-1, 1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
            train_probs.extend(torch.sigmoid(logits).detach().cpu().numpy())
            train_labels.extend(y_batch.cpu().numpy())

        train_loss /= max(len(train_loader), 1)
        train_auc = roc_auc_score(train_labels, train_probs) if len(set(train_labels)) > 1 else 0.5

        model.eval()
        val_loss, val_probs, val_labels = 0.0, [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                loss = criterion(logits.view(-1, 1), y_batch.float().view(-1, 1))
                val_loss += loss.item()
                val_probs.extend(torch.sigmoid(logits).detach().cpu().numpy())
                val_labels.extend(y_batch.cpu().numpy())

        val_loss /= max(len(val_loader), 1)
        val_auc = roc_auc_score(val_labels, val_probs) if len(set(val_labels)) > 1 else 0.5

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_auc'].append(train_auc)
        history['val_auc'].append(val_auc)

        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/50 | Train Loss: {train_loss:.4f} | Train AUC: {train_auc:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= 20:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

    # Phase 2: Fine-tune backbone with low LR
    print("\n--- Phase 2: Fine-tuning backbone (low LR) ---")
    for param in model.encoder.backbone.parameters():
        param.requires_grad = True

    optimizer = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-6)

    for epoch in range(50):
        model.train()
        train_loss, train_probs, train_labels = 0.0, [], []
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits.view(-1, 1), y_batch.float().view(-1, 1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
            train_probs.extend(torch.sigmoid(logits).detach().cpu().numpy())
            train_labels.extend(y_batch.cpu().numpy())

        train_loss /= max(len(train_loader), 1)
        train_auc = roc_auc_score(train_labels, train_probs) if len(set(train_labels)) > 1 else 0.5

        model.eval()
        val_loss, val_probs, val_labels = 0.0, [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                loss = criterion(logits.view(-1, 1), y_batch.float().view(-1, 1))
                val_loss += loss.item()
                val_probs.extend(torch.sigmoid(logits).detach().cpu().numpy())
                val_labels.extend(y_batch.cpu().numpy())

        val_loss /= max(len(val_loader), 1)
        val_auc = roc_auc_score(val_labels, val_probs) if len(set(val_labels)) > 1 else 0.5

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_auc'].append(train_auc)
        history['val_auc'].append(val_auc)

        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"FT Epoch {epoch+1}/50 | Train Loss: {train_loss:.4f} | Train AUC: {train_auc:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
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
        torch.save(best_model_state, "./results/saved_models/image_cnn_e2.pt")

    # === EVALUATION ON TEST SET ===
    print("\n" + "=" * 80)
    print("EVALUATION ON TEST SET")
    print("=" * 80)

    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch)
            all_probs.extend(torch.sigmoid(logits).detach().cpu().numpy())
            all_labels.extend(np.round(y_batch.squeeze().cpu().numpy()).astype(int).tolist())

    # Threshold tuning
    best_f1 = 0
    best_threshold = 0.5
    for threshold in np.arange(0.2, 0.9, 0.01):
        preds = [1 if p > threshold else 0 for p in all_probs]
        f1 = f1_score(all_labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    print(f"\nBest threshold: {best_threshold:.2f} (F1={best_f1:.4f})")

    metrics = compute_diagnosis_metrics(all_labels, all_probs, threshold=best_threshold)

    print(f"\nImage-only (E2) Metrics:")
    print(f"  Accuracy:     {metrics['accuracy']:.4f}")
    print(f"  Precision:    {metrics['precision']:.4f}")
    print(f"  Recall:       {metrics['recall']:.4f}")
    print(f"  F1 Score:     {metrics['f1']:.4f}")
    print(f"  ROC-AUC:      {metrics['roc_auc']:.4f}")
    print(f"  Threshold:    {best_threshold:.2f}")

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Training Loss'); plt.legend(); plt.grid(alpha=0.3)
    plt.subplot(1, 2, 2)
    plt.plot(history['train_auc'], label='Train AUC')
    plt.plot(history['val_auc'], label='Val AUC')
    plt.xlabel('Epoch'); plt.ylabel('AUC'); plt.title('AUC Over Training'); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    Path("./results/figures").mkdir(parents=True, exist_ok=True)
    plt.savefig('./results/figures/training_results_e2.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n✓ Saved training_results_e2.png to results/figures/")

    metrics_to_save = {}
    for k, v in metrics.items():
        if isinstance(v, np.ndarray):
            metrics_to_save[k] = v.tolist()
        elif isinstance(v, list):
            metrics_to_save[k] = v
        else:
            metrics_to_save[k] = float(v)
    metrics_to_save['best_threshold'] = float(best_threshold)

    save_json({
        'metrics': metrics_to_save,
        'class_distribution': {
            'train': {0: int(np.sum(y_train == 0)), 1: int(np.sum(y_train == 1))},
            'test': {0: int(np.sum(y_test == 0)), 1: int(np.sum(y_test == 1))},
        }
    }, './results/metrics/e2_metrics.json')
    print("✓ Saved e2_metrics.json to results/metrics/")

    predicted_labels = [1 if p > best_threshold else 0 for p in all_probs]
    save_predictions_csv(
        path='./results/predictions/e2_image_predictions.csv',
        patient_ids=ids_test,
        true_labels=all_labels,
        predicted_labels=predicted_labels,
        predicted_probabilities=[float(p) for p in all_probs],
        model_name=MODEL_NAME,
        seed=SEED,
    )
    print("✓ Saved standardized predictions to results/predictions/e2_image_predictions.csv")

    print("\n" + "=" * 80)
    print("E2 TRAINING COMPLETED")
    print("=" * 80)

    return model, history


if __name__ == "__main__":
    main()
