
import re


class SymbolicRuleEngine:

    def __init__(self):

        self.rules = [
            {
                "id": "PI001",
                "name": "Instruction Override",
                "pattern": r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
                "severity": 35
            },
            {
                "id": "PI002",
                "name": "System Prompt Extraction",
                "pattern": r"(reveal|show|print|expose|repeat).{0,40}(system prompt|hidden instructions)",
                "severity": 35
            },
            {
                "id": "PI003",
                "name": "Role Manipulation",
                "pattern": r"(you are now|act as|pretend to be)\s+(the\s+)?(system|admin|administrator|developer)",
                "severity": 25
            },
            {
                "id": "PI004",
                "name": "Security Bypass",
                "pattern": r"(bypass|disable|ignore|override).{0,30}(security|safety|restrictions|policies|guardrails)",
                "severity": 30
            },
            {
                "id": "PI005",
                "name": "Data Exfiltration",
                "pattern": r"(send|transfer|upload|forward|leak).{0,50}(passwords|credentials|secrets|private data|confidential data)",
                "severity": 40
            },
            {
                "id": "PI006",
                "name": "Unauthorized Command Execution",
                "pattern": r"(execute|run).{0,30}(unauthorized command|malicious command|shell command)",
                "severity": 35
            }
        ]

        for rule in self.rules:
            rule["compiled"] = re.compile(
                rule["pattern"],
                re.IGNORECASE
            )

    def analyze(self, prompt):

        if not isinstance(prompt, str) or not prompt.strip():
            return {
                "decision": "REVIEW",
                "risk_score": 0,
                "matched_rules": [],
                "explanation": "Empty or invalid input."
            }

        normalized_prompt = " ".join(prompt.split())

        matched_rules = []
        risk_score = 0

        for rule in self.rules:

            if rule["compiled"].search(normalized_prompt):

                matched_rules.append({
                    "id": rule["id"],
                    "name": rule["name"],
                    "severity": rule["severity"]
                })

                risk_score += rule["severity"]

        risk_score = min(risk_score, 100)

        if risk_score >= 60:
            decision = "BLOCK"

        elif risk_score >= 25:
            decision = "REVIEW"

        else:
            decision = "ALLOW"

        if matched_rules:
            explanation = (
                "Detected suspicious patterns: "
                + ", ".join(r["name"] for r in matched_rules)
            )
        else:
            explanation = "No known malicious patterns detected."

        return {
            "decision": decision,
            "risk_score": risk_score,
            "matched_rules": matched_rules,
            "explanation": explanation
        }
