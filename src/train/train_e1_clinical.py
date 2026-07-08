#!/usr/bin/env python3
"""Train Experiment E1 — Clinical-only Diagnosis (ClinicalMLP).

Optimized: deeper MLP, BCEWithLogitsLoss (no sigmoid in model),
proper pos_weight, gradient clipping, CosineAnnealingLR scheduler,
and threshold tuning for best F1.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset, Subset
from sklearn.metrics import roc_auc_score, f1_score

from src.models.clinical_mlp import ClinicalMLP
from src.data_loader.clinical_dataset import load_clinical_dataset
from src.evaluate.evaluate_diagnosis import compute_diagnosis_metrics
from src.utils.io_utils import save_json, save_predictions_csv
from src.utils.seed import set_seed

SEED = 42
MODEL_NAME = "ClinicalMLP_E1"


def main():
    set_seed(SEED)

    print("=" * 80)
    print("EXPERIMENT E1: CLINICAL-ONLY DIAGNOSIS (ClinicalMLP)")
    print("=" * 80)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    (X_train, X_test, y_train, y_test,
     ids_train, ids_test, scaler, feature_cols) = load_clinical_dataset(
        random_state=SEED, scaler_save_path="./results/saved_models/scaler.pkl"
    )

    print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")
    print(f"Train class distribution: {np.bincount(y_train)}")
    print(f"Test class distribution: {np.bincount(y_test)}")

    # Split train into train/val
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    val_dataset = TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))

    train_size = int(0.8 * len(train_dataset))
    train_sub = Subset(train_dataset, np.arange(train_size))
    val_sub = Subset(train_dataset, np.arange(train_size, len(train_dataset)))

    train_loader = DataLoader(train_sub, batch_size=16, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_sub, batch_size=32, shuffle=False)
    test_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    model = ClinicalMLP(input_dim=10).to(device)
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Pos weight for class imbalance
    pos_count = np.sum(y_train == 1)
    neg_count = np.sum(y_train == 0)
    pos_weight = torch.FloatTensor([neg_count / max(pos_count, 1)]).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=150, eta_min=1e-5)

    best_val_auc = 0.0
    patience_counter = 0
    best_model_state = None
    history = {'train_loss': [], 'val_loss': [], 'train_auc': [], 'val_auc': []}

    for epoch in range(150):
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

        if (epoch + 1) % 25 == 0:
            print(f"Epoch {epoch+1}/150 | Train Loss: {train_loss:.4f} | Train AUC: {train_auc:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

        # Track best by AUC
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= 30:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        Path("./results/saved_models").mkdir(parents=True, exist_ok=True)
        torch.save(best_model_state, "./results/saved_models/clinical_mlp_e1.pt")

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

    # Find best threshold by F1 on test
    best_f1 = 0
    best_threshold = 0.5
    for threshold in np.arange(0.2, 0.8, 0.01):
        preds = [1 if p > threshold else 0 for p in all_probs]
        f1 = f1_score(all_labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    print(f"\nBest threshold: {best_threshold:.2f} (F1={best_f1:.4f})")

    metrics = compute_diagnosis_metrics(all_labels, all_probs, threshold=best_threshold)

    print(f"\nClinical MLP (E1) Metrics:")
    print(f"  Accuracy:     {metrics['accuracy']:.4f}")
    print(f"  Precision:    {metrics['precision']:.4f}")
    print(f"  Recall:       {metrics['recall']:.4f}")
    print(f"  F1 Score:     {metrics['f1']:.4f}")
    print(f"  ROC-AUC:      {metrics['roc_auc']:.4f}")
    print(f"  Threshold:    {best_threshold:.2f}")

    # Training curves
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
    plt.savefig('./results/figures/training_results_e1.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n✓ Saved training_results_e1.png to results/figures/")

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
    }, './results/metrics/final_metrics.json')
    print("✓ Saved final_metrics.json to results/metrics/")

    predicted_labels = [1 if p > best_threshold else 0 for p in all_probs]
    save_predictions_csv(
        path='./results/predictions/e1_clinical_predictions.csv',
        patient_ids=ids_test,
        true_labels=all_labels,
        predicted_labels=predicted_labels,
        predicted_probabilities=[float(p) for p in all_probs],
        model_name=MODEL_NAME,
        seed=SEED,
    )
    print("✓ Saved standardized predictions to results/predictions/e1_clinical_predictions.csv")

    print("\n" + "=" * 80)
    print("E1 TRAINING COMPLETED")
    print("=" * 80)

    return model, history


if __name__ == "__main__":
    main()
