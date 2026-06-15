"""
Train Model Script
Builds dataset from realistic CI/CD logs via extract_features(), trains XGBoost, evaluates.

    python scripts/train_model.py
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.feature_extractor import FEATURE_NAMES, extract_features
from src.training_logs import CLASS_NAMES, generate_training_logs

TARGET_COLUMN = "status"
RANDOM_SEED = 42
N_PER_CLASS = 120

N_ESTIMATORS = 200
MAX_DEPTH = 8
LEARNING_RATE = 0.08


def build_dataset_from_logs(n_per_class: int = N_PER_CLASS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Every row is extract_features(log) — identical semantics to inference."""
    rows = []
    for log_text, class_idx in generate_training_logs(n_per_class=n_per_class, seed=seed):
        features = extract_features(log_text)
        rows.append(features + [class_idx])

    columns = FEATURE_NAMES + [TARGET_COLUMN]
    return pd.DataFrame(rows, columns=columns)


def main() -> None:
    project_root = PROJECT_ROOT
    dataset_path = os.path.join(project_root, "data", "dataset.csv")
    model_dir = os.path.join(project_root, "models")
    model_path = os.path.join(model_dir, "model.pkl")

    print("[+] Building dataset from realistic logs (extract_features)...")
    df = build_dataset_from_logs(n_per_class=N_PER_CLASS, seed=RANDOM_SEED)
    os.makedirs(os.path.dirname(dataset_path), exist_ok=True)
    df.to_csv(dataset_path, index=False)
    print(f"    [OK] {len(df)} samples -> {dataset_path}")
    print("    Class distribution:")
    for class_idx, class_name in enumerate(CLASS_NAMES):
        count = (df[TARGET_COLUMN] == class_idx).sum()
        print(f"      {class_name:<25s}: {count:3d}")
    print()

    X = df[FEATURE_NAMES]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    print(f"[+] Train: {len(X_train)} | Test: {len(X_test)}\n")

    print("[+] Training XGBoost multi-class classifier...")
    model = XGBClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        learning_rate=LEARNING_RATE,
        random_state=RANDOM_SEED,
        objective="multi:softprob",
        num_class=len(CLASS_NAMES),
        eval_metric="mlogloss",
        verbosity=0,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"[+] Test Accuracy: {accuracy * 100:.2f}%\n")
    print("[+] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=3, zero_division=0))

    print("[+] Confusion Matrix (rows=true, cols=pred):")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    print()

    precision = precision_score(y_test, y_pred, average=None, zero_division=0)
    recall = recall_score(y_test, y_pred, average=None, zero_division=0)
    f1 = f1_score(y_test, y_pred, average=None, zero_division=0)
    print("[+] Per-class metrics:")
    for i, name in enumerate(CLASS_NAMES):
        print(
            f"    {name:<25s}  P={precision[i]:.3f}  R={recall[i]:.3f}  F1={f1[i]:.3f}"
        )
    print(f"    {'macro avg':<25s}  P={precision_score(y_test, y_pred, average='macro', zero_division=0):.3f}  "
          f"R={recall_score(y_test, y_pred, average='macro', zero_division=0):.3f}  "
          f"F1={f1_score(y_test, y_pred, average='macro', zero_division=0):.3f}")
    print()

    importances = model.feature_importances_
    print("[+] Feature Importances:")
    for name, imp in sorted(zip(FEATURE_NAMES, importances), key=lambda x: -x[1]):
        bar = "#" * int(imp * 50)
        print(f"    {name:<25s} {imp:.4f}  {bar}")
    print()

    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, model_path)
    size_kb = os.path.getsize(model_path) / 1024
    print(f"[OK] Model saved -> {model_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
