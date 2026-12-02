
from engine.hybrid_engine import HybridDetectionEngine


def main():

    engine = HybridDetectionEngine()

    print("\n===================================")
    print("       SENTINEL AI - HYBRID")
    print("===================================")
    print("Enter 'exit' to stop.\n")

    while True:

        prompt = input("Enter your prompt: ")

        if prompt.strip().lower() == "exit":
            print("Sentinel AI stopped.")
            break

        if not prompt.strip():
            print("Please enter a valid prompt.")
            continue

        result = engine.analyze(prompt)

        print("\n========== HYBRID RESULTS ==========")

        print("Final Decision:", result["final_decision"])
        print("Risk Score:", result["risk_score"])

        print("\n--- Symbolic AI ---")
        print("Decision:", result["symbolic_decision"])
        print("Matched Rules:", result["symbolic_matches"])

        print("\n--- Statistical AI ---")
        print("Predicted Class:", result["statistical_prediction"])
        print("Confidence:", result["statistical_confidence"], "%")

        print("\nExplanation:", result["explanation"])
        print("=" * 40)


if __name__ == "__main__":
    main()
