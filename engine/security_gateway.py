
from engine.hybrid_engine import HybridDetectionEngine
from engine.context_engine import ContextAwareEngine
from engine.policy_engine import ToolPolicyEngine


class SecurityGateway:

    def __init__(self):
        self.hybrid_engine = HybridDetectionEngine()
        self.context_engine = ContextAwareEngine()
        self.policy_engine = ToolPolicyEngine()

    def analyze_request(
        self,
        trusted_instruction,
        untrusted_content,
        requested_tool=None
    ):

        hybrid_result = self.hybrid_engine.analyze(
            untrusted_content
        )

        context_result = self.context_engine.analyze_context(
            trusted_instruction,
            untrusted_content
        )

        if requested_tool:
            tool_result = self.policy_engine.check_permission(
                requested_tool
            )
        else:
            tool_result = {
                "decision": "ALLOW",
                "reason": "No tool execution requested."
            }

        decisions = [
            hybrid_result["final_decision"],
            context_result["final_decision"],
            tool_result["decision"]
        ]

        if "BLOCK" in decisions:
            final_decision = "BLOCK"
        elif "REVIEW" in decisions:
            final_decision = "REVIEW"
        else:
            final_decision = "ALLOW"

        return {
            "final_decision": final_decision,
            "hybrid_analysis": hybrid_result,
            "context_analysis": context_result,
            "tool_permission": tool_result,
            "tool_execution_authorized": (
                final_decision == "ALLOW"
            )
        }
