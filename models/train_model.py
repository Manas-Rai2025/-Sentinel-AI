
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

DATA_PATH = Path("data/processed/cleaned_dataset.csv")
MODEL_DIR = Path("models/saved_model")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# UPDATE THESE AFTER CHECKING YOUR DATASET
TEXT_COLUMN = "text"
LABEL_COLUMN = "base_class"

# Validate columns
if TEXT_COLUMN not in df.columns:
    raise ValueError(f"Text column not found: {TEXT_COLUMN}")

if LABEL_COLUMN not in df.columns:
    raise ValueError(f"Label column not found: {LABEL_COLUMN}")

# Clean required columns
df = df[[TEXT_COLUMN, LABEL_COLUMN]].dropna()

X = df[TEXT_COLUMN].astype(str)
y = df[LABEL_COLUMN]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Build ML pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )
])

# Train
print("Training Statistical AI Classifier...")

model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
print("\nAccuracy:")
print(accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save model
joblib.dump(model, MODEL_DIR / "statistical_model.pkl")

print("\nModel saved successfully!")
