
import joblib
from pathlib import Path
from engine.rule_engine import SymbolicRuleEngine


class HybridDetectionEngine:

    def __init__(self):
        self.symbolic_engine = SymbolicRuleEngine()

        model_path = Path(
            "models/saved_model/statistical_model.pkl"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        self.statistical_model = joblib.load(model_path)

    def analyze(self, prompt):

        symbolic_result = self.symbolic_engine.analyze(prompt)

        ml_prediction = self.statistical_model.predict([prompt])[0]

        probabilities = self.statistical_model.predict_proba([prompt])[0]

        ml_confidence = round(
            max(probabilities) * 100, 2
        )

        return {
            "final_decision": symbolic_result["decision"],
            "risk_score": symbolic_result["risk_score"],
            "symbolic_decision": symbolic_result["decision"],
            "symbolic_matches": symbolic_result["matched_rules"],
            "statistical_prediction": str(ml_prediction),
            "statistical_confidence": ml_confidence,
            "explanation": symbolic_result["explanation"]
        }
