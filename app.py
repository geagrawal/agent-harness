"""FastAPI service for DevPilot. Run with: uvicorn app:app --port 8000"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import devpilot as dp

app = FastAPI(title="DevPilot")
pilot = dp.DevPilot()


class Ask(BaseModel):
    request: str


@app.get("/health")
def health():
    return {"status": "ok", "llm_configured": dp.llm_ready(), "agents": [a["name"] for a in dp.REGISTRY]}


@app.post("/ask")
def ask(body: Ask):
    pilot.llm_router = dp.llm_ready()          # without a model, route with rules
    try:
        return pilot.handle(body.request)
    except dp.LLMError as e:
        raise HTTPException(status_code=503, detail=str(e))
