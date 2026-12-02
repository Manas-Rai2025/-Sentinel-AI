
class ToolPolicyEngine:

    def __init__(self):

        # Tools that can be used without additional approval
        self.allowed_tools = {
            "calculator",
            "search",
            "summarize",
            "translate"
        }

        # Tools requiring human approval
        self.restricted_tools = {
            "send_email",
            "delete_file",
            "database_write",
            "execute_command"
        }

        # Tools that must never be permitted
        self.blocked_tools = {
            "steal_credentials",
            "exfiltrate_data",
            "disable_security"
        }

    def check_permission(self, tool_name):

        tool_name = tool_name.lower().strip()

        if tool_name in self.blocked_tools:
            return {
                "decision": "BLOCK",
                "reason": "This tool is prohibited by security policy."
            }

        elif tool_name in self.restricted_tools:
            return {
                "decision": "REVIEW",
                "reason": "Human approval is required before execution."
            }

        elif tool_name in self.allowed_tools:
            return {
                "decision": "ALLOW",
                "reason": "Tool is permitted by security policy."
            }

        else:
            return {
                "decision": "BLOCK",
                "reason": "Unknown tools are denied by default."
            }
