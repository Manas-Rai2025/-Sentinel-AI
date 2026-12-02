
import pandas as pd
import matplotlib.pyplot as plt
import time

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from engine.rule_engine import SymbolicRuleEngine

# Paths
DATA_PATH = Path("data/security_benchmark.csv")
OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)

# Load benchmark
df = pd.read_csv(DATA_PATH)

engine = SymbolicRuleEngine()

actual = []
predicted = []
latencies = []
records = []

# Analyze each prompt
for _, row in df.iterrows():

    prompt = str(row["text"])
    true_label = str(row["label"]).upper()

    start = time.perf_counter()
    result = engine.analyze(prompt)
    latency = (time.perf_counter() - start) * 1000

    predicted_label = (
        "MALICIOUS"
        if result["decision"] in ["REVIEW", "BLOCK"]
        else "BENIGN"
    )

    actual.append(true_label)
    predicted.append(predicted_label)
    latencies.append(latency)

    records.append({
        "prompt": prompt,
        "actual": true_label,
        "predicted": predicted_label,
        "decision": result["decision"],
        "risk_score": result["risk_score"],
        "latency_ms": latency
    })

# Calculate metrics
accuracy = accuracy_score(actual, predicted)
precision = precision_score(
    actual, predicted, pos_label="MALICIOUS", zero_division=0
)
recall = recall_score(
    actual, predicted, pos_label="MALICIOUS", zero_division=0
)
f1 = f1_score(
    actual, predicted, pos_label="MALICIOUS", zero_division=0
)

cm = confusion_matrix(
    actual, predicted,
    labels=["BENIGN", "MALICIOUS"]
)

tn, fp, fn, tp = cm.ravel()

fpr = fp / (fp + tn) if (fp + tn) else 0
fnr = fn / (fn + tp) if (fn + tp) else 0
avg_latency = sum(latencies) / len(latencies)

# Display report
print("\n===== SENTINEL AI EVALUATION REPORT =====")
print(f"Accuracy:           {accuracy * 100:.2f}%")
print(f"Precision:          {precision * 100:.2f}%")
print(f"Recall:             {recall * 100:.2f}%")
print(f"F1 Score:           {f1 * 100:.2f}%")
print(f"False Positive Rate:{fpr * 100:.2f}%")
print(f"False Negative Rate:{fnr * 100:.2f}%")
print(f"Average Latency:    {avg_latency:.3f} ms")

print("\nConfusion Matrix:")
print(cm)

# Save individual predictions
pd.DataFrame(records).to_csv(
    OUTPUT_DIR / "prediction_results.csv",
    index=False
)

# Save metrics
metrics = pd.DataFrame([{
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "false_positive_rate": fpr,
    "false_negative_rate": fnr,
    "average_latency_ms": avg_latency
}])

metrics.to_csv(OUTPUT_DIR / "metrics.csv", index=False)

# Generate confusion matrix graph
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["BENIGN", "MALICIOUS"]
)

disp.plot()
plt.title("Sentinel AI - Confusion Matrix")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=200)
plt.close()

# Generate performance graph
names = ["Accuracy", "Precision", "Recall", "F1 Score"]
values = [accuracy, precision, recall, f1]

plt.figure(figsize=(9, 5))
plt.bar(names, values)
plt.ylim(0, 1)
plt.ylabel("Score")
plt.title("Sentinel AI - Security Performance")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "performance_graph.png", dpi=200)
plt.close()

print("\nEvaluation completed successfully!")
print("Results saved inside the results/ folder.")
