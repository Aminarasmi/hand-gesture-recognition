
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ====================================
# 1. DATASET LOCATION
# ====================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

LETTERS = ["A", "B", "C", "I", "L", "M", "N", "Y"]

# ====================================
# 2. LOAD DATASET
# ====================================

dataframes = []

for letter in LETTERS:

    file_path = DATA_DIR / f"{letter}.csv"

    df = pd.read_csv(
        file_path,
        header=None
    )

    dataframes.append(df)

    print(
        f"Loaded {letter}: {len(df)} samples"
    )

# Combine all five datasets
dataset = pd.concat(
    dataframes,
    ignore_index=True
)

print("\nTotal samples:", len(dataset))

# ====================================
# 3. FEATURES AND LABELS
# ====================================

# First column = ASL letter
y = dataset.iloc[:, 0]

# Remaining 63 columns = landmarks
X = dataset.iloc[:, 1:]

print("Feature shape:", X.shape)
print("Label shape:", y.shape)

# ====================================
# 4. TRAIN-TEST SPLIT
# ====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# ====================================
# 5. TRAIN RANDOM FOREST
# ====================================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

print("\nTraining Random Forest...")

model.fit(X_train, y_train)

print("Training completed!")

# ====================================
# 6. MAKE PREDICTIONS
# ====================================

y_pred = model.predict(X_test)

# ====================================
# 7. EVALUATE MODEL
# ====================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=LETTERS
    )
)

# ====================================
# 8. SAVE TRAINED MODEL
# ====================================

model_path = BASE_DIR / "asl_model.joblib"

joblib.dump(model, model_path)

print("\nModel saved successfully!")
print("Location:", model_path)
