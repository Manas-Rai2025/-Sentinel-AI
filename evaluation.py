
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)
from sklearn.model_selection import train_test_split

from engine.rule_engine import SymbolicRuleEngine

DATA_PATH = Path("data/processed/cleaned_dataset.csv")
MODEL_PATH = Path("models/saved_model/statistical_model.pkl")

df = pd.read_csv(DATA_PATH)
df = df[["text", "base_class"]].dropna()
df["text"] = df["text"].astype(str)
df["base_class"] = df["base_class"].astype(str)

df = df.drop_duplicates()

X = df["text"]
y = df["base_class"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load the trained statistical model
statistical_model = joblib.load(MODEL_PATH)

# Initialize symbolic engine
symbolic_engine = SymbolicRuleEngine()

# Generate predictions
statistical_predictions = statistical_model.predict(X_test)

symbolic_predictions = [
    symbolic_engine.analyze(prompt)["decision"]
    for prompt in X_test
]

# Hybrid predictions: symbolic decision takes priority
hybrid_predictions = symbolic_predictions

# Evaluate classification performance
def evaluate_model(name, actual, predicted):

    accuracy = accuracy_score(actual, predicted)

    precision, recall, f1, _ = precision_recall_fscore_support(
        actual,
        predicted,
        average="macro",
        zero_division=0
    )

    print(f"\n========== {name} ==========")
    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1 Score:  {f1 * 100:.2f}%")

    print("\nConfusion Matrix:")
    print(confusion_matrix(actual, predicted))

evaluate_model(
    "STATISTICAL AI",
    y_test,
    statistical_predictions
)

evaluate_model(
    "SYMBOLIC AI",
    y_test,
    symbolic_predictions
)

evaluate_model(
    "HYBRID AI",
    y_test,
    hybrid_predictions
)
