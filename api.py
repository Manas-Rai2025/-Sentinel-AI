
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from engine.hybrid_engine import HybridDetectionEngine

app = FastAPI(
    title="Sentinel AI",
    description="AI Agent Prompt Injection Detection System",
    version="1.0.0"
)

engine = HybridDetectionEngine()


class PromptRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Prompt to analyze"
    )


@app.get("/")
def home():
    return {
        "project": "Sentinel AI",
        "status": "running",
        "message": "Prompt Injection Defense API"
    }


@app.post("/analyze")
def analyze_prompt(request: PromptRequest):

    try:
        result = engine.analyze(request.prompt)
        return result

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Prompt analysis failed."
        ) from error
