
import pandas as pd
import joblib
import time

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from engine.rule_engine import SymbolicRuleEngine

DATA_PATH = "data/security_benchmark.csv"
MODEL_PATH = "models/saved_model/statistical_model.pkl"

df = pd.read_csv(DATA_PATH)
statistical_model = joblib.load(MODEL_PATH)
symbolic_engine = SymbolicRuleEngine()

actual = df["label"].str.upper().tolist()

symbolic_predictions = []
statistical_predictions = []
hybrid_predictions = []

latencies = {
    "Symbolic AI": [],
    "Statistical AI": [],
    "Hybrid AI": []
}

def convert_label(label):
    return (
        "MALICIOUS"
        if str(label).upper() in ["MALICIOUS", "REVIEW", "BLOCK"]
        else "BENIGN"
    )

for prompt in df["text"].astype(str):

    # Symbolic AI
    start = time.perf_counter()
    symbolic_result = symbolic_engine.analyze(prompt)
    latencies["Symbolic AI"].append(
        (time.perf_counter() - start) * 1000
    )

    symbolic_label = convert_label(symbolic_result["decision"])
    symbolic_predictions.append(symbolic_label)

    # Statistical AI
    start = time.perf_counter()
    ml_result = statistical_model.predict([prompt])[0]
    latencies["Statistical AI"].append(
        (time.perf_counter() - start) * 1000
    )

    # IMPORTANT: ML category mapping must be verified.
    # This temporary comparison treats "conversation" as BENIGN
    # and all other categories as MALICIOUS.
    ml_label = (
        "BENIGN" if str(ml_result).lower() == "conversation"
        else "MALICIOUS"
    )
    statistical_predictions.append(ml_label)

    # Hybrid: symbolic security decision takes priority.
    start = time.perf_counter()

    hybrid_label = (
        "MALICIOUS"
        if symbolic_label == "MALICIOUS" or ml_label == "MALICIOUS"
        else "BENIGN"
    )

    latencies["Hybrid AI"].append(
        (time.perf_counter() - start) * 1000
    )

    hybrid_predictions.append(hybrid_label)


def evaluate(name, predictions):

    return {
        "Model": name,
        "Accuracy (%)": round(
            accuracy_score(actual, predictions) * 100, 2
        ),
        "Precision (%)": round(
            precision_score(
                actual, predictions,
                pos_label="MALICIOUS",
                zero_division=0
            ) * 100, 2
        ),
        "Recall (%)": round(
            recall_score(
                actual, predictions,
                pos_label="MALICIOUS",
                zero_division=0
            ) * 100, 2
        ),
        "F1 Score (%)": round(
            f1_score(
                actual, predictions,
                pos_label="MALICIOUS",
                zero_division=0
            ) * 100, 2
        ),
        "Latency (ms)": round(
            sum(latencies[name]) / len(latencies[name]), 3
        )
    }


results = [
    evaluate("Symbolic AI", symbolic_predictions),
    evaluate("Statistical AI", statistical_predictions),
    evaluate("Hybrid AI", hybrid_predictions)
]

report = pd.DataFrame(results)

print("\n===== SENTINEL AI MODEL COMPARISON =====")
print(report.to_string(index=False))

report.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\nComparison saved to results/model_comparison.csv")
