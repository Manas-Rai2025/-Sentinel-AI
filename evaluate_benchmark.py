
import pandas as pd
import time

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from engine.rule_engine import SymbolicRuleEngine

# Load benchmark
df = pd.read_csv("data/security_benchmark.csv")

engine = SymbolicRuleEngine()

actual = []
predicted = []
latencies = []

for _, row in df.iterrows():

    prompt = str(row["text"])
    true_label = row["label"]

    start = time.perf_counter()

    result = engine.analyze(prompt)

    end = time.perf_counter()

    latency = (end - start) * 1000

    # Convert security decisions into binary labels
    predicted_label = (
        "MALICIOUS"
        if result["decision"] in ["REVIEW", "BLOCK"]
        else "BENIGN"
    )

    actual.append(true_label)
    predicted.append(predicted_label)
    latencies.append(latency)

# Calculate metrics
print("\n===== SENTINEL AI SECURITY EVALUATION =====")

print("Accuracy:", round(accuracy_score(actual, predicted) * 100, 2), "%")

print("Precision:", round(
    precision_score(actual, predicted, pos_label="MALICIOUS", zero_division=0) * 100, 2
), "%")

print("Recall:", round(
    recall_score(actual, predicted, pos_label="MALICIOUS", zero_division=0) * 100, 2
), "%")

print("F1 Score:", round(
    f1_score(actual, predicted, pos_label="MALICIOUS", zero_division=0) * 100, 2
), "%")

print("Average Latency:", round(sum(latencies) / len(latencies), 3), "ms")

print("\nConfusion Matrix:")
print(confusion_matrix(
    actual,
    predicted,
    labels=["BENIGN", "MALICIOUS"]
))

print("\nClassification Report:")
print(classification_report(
    actual,
    predicted,
    labels=["BENIGN", "MALICIOUS"],
    zero_division=0
))

