
import joblib
from pathlib import Path

MODEL_PATH = Path("models/saved_model/statistical_model.pkl")

# Load trained model
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Trained model not found. Run models/train_model.py first."
    )

model = joblib.load(MODEL_PATH)

def predict_prompt(prompt):
    if not prompt.strip():
        return {
            "prediction": "INVALID INPUT",
            "confidence": 0.0
        }

    prediction = model.predict([prompt])[0]

    probabilities = model.predict_proba([prompt])[0]
    confidence = max(probabilities) * 100

    return {
        "prediction": prediction,
        "confidence": round(confidence, 2)
    }

# Interactive testing
print("\n===== SENTINEL AI: STATISTICAL DETECTOR =====")
print("Enter 'exit' to stop.\n")

while True:
    prompt = input("Enter your prompt: ")

    if prompt.lower().strip() == "exit":
        print("Sentinel AI stopped.")
        break

    result = predict_prompt(prompt)

    print("\nPrediction:", result["prediction"])
    print("Confidence:", result["confidence"], "%")
    print("-" * 45)
