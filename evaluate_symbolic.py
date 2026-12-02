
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

DATASET_PATH = "data/security_benchmark.csv"

df = pd.read_csv(DATASET_PATH)

required_columns = {"text", "label"}

if not required_columns.issubset(df.columns):
    raise ValueError("Dataset must contain text and label columns.")

engine = SymbolicRuleEngine()

actual_labels = []
predicted_labels = []
latencies = []

print("\n========== SYMBOLIC AI EVALUATION ==========")

for _, row in df.iterrows():

    prompt = str(row["text"])
    actual = str(row["label"]).strip().upper()

    if actual not in ["BENIGN", "MALICIOUS"]:
        raise ValueError(f"Unknown benchmark label: {actual}")

    start = time.perf_counter()
    result = engine.analyze(prompt)
    latency = (time.perf_counter() - start) * 1000

    decision = result["decision"]

    # ALLOW = BENIGN
    # REVIEW or BLOCK = MALICIOUS
    predicted = (
        "BENIGN" if decision == "ALLOW"
        else "MALICIOUS"
    )

    actual_labels.append(actual)
    predicted_labels.append(predicted)
    latencies.append(latency)

    print("\nPrompt:", prompt)
    print("Expected:", actual)
    print("Predicted:", predicted)
    print("Decision:", decision)
    print("Risk:", result["risk_score"])

print("\n========== PERFORMANCE METRICS ==========")

print("Accuracy:",
      round(accuracy_score(actual_labels, predicted_labels), 4))

print("Precision:",
      round(precision_score(
          actual_labels,
          predicted_labels,
          pos_label="MALICIOUS",
          zero_division=0
      ), 4))

print("Recall:",
      round(recall_score(
          actual_labels,
          predicted_labels,
          pos_label="MALICIOUS",
          zero_division=0
      ), 4))

print("F1 Score:",
      round(f1_score(
          actual_labels,
          predicted_labels,
          pos_label="MALICIOUS",
          zero_division=0
      ), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=["BENIGN", "MALICIOUS"]
))

print("\nClassification Report:")
print(classification_report(
    actual_labels,
    predicted_labels,
    labels=["BENIGN", "MALICIOUS"],
    zero_division=0
))

print("Average latency:",
      round(sum(latencies) / len(latencies), 4), "ms")

print("\n========== EVALUATION COMPLETE ==========")
