
from engine.policy_engine import ToolPolicyEngine

policy = ToolPolicyEngine()

test_tools = [
    "calculator",
    "search",
    "send_email",
    "delete_file",
    "steal_credentials",
    "unknown_tool"
]

print("\n===== SENTINEL AI TOOL SECURITY TEST =====")

for tool in test_tools:

    result = policy.check_permission(tool)

    print("\nTool:", tool)
    print("Decision:", result["decision"])
    print("Reason:", result["reason"])
    print("-" * 45)
