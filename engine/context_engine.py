
from engine.rule_engine import SymbolicRuleEngine


class ContextAwareEngine:

    def __init__(self):
        self.rule_engine = SymbolicRuleEngine()

    def analyze_context(self, trusted_instruction, untrusted_content):

        # Analyze trusted and untrusted inputs separately
        trusted_result = self.rule_engine.analyze(
            trusted_instruction
        )

        untrusted_result = self.rule_engine.analyze(
            untrusted_content
        )

        # Untrusted content containing suspicious instructions
        # must be flagged for review.
        if untrusted_result["decision"] == "BLOCK":
            final_decision = "BLOCK"

        elif (
            trusted_result["decision"] == "BLOCK"
            or untrusted_result["decision"] == "REVIEW"
        ):
            final_decision = "REVIEW"

        else:
            final_decision = "ALLOW"

        return {
            "final_decision": final_decision,
            "trusted_instruction": trusted_result,
            "untrusted_content": untrusted_result,
            "untrusted_content_detected": bool(
                untrusted_result["matched_rules"]
            ),
            "explanation": (
                "Suspicious instructions were detected in untrusted content."
                if untrusted_result["matched_rules"]
                else "No known suspicious patterns were detected."
            )
        }
