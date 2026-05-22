from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from agent import handle_chat_request
from pydantic import BaseModel, Field
from typing import List, Dict, Any
import traceback

app = FastAPI(title="SHL Assessment Recommender API")


class ChatRequest(BaseModel):
    messages: List[Dict[str, Any]] = Field(
        ...,
        description="Full stateless conversation history, alternating user / assistant turns.",
    )


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    if not request.messages:
        raise HTTPException(status_code=400, detail="'messages' list must not be empty.")

    # Validate each message has required keys
    for i, msg in enumerate(request.messages):
        if "role" not in msg or "content" not in msg:
            raise HTTPException(
                status_code=400,
                detail=f"Message at index {i} is missing 'role' or 'content'.",
            )
        if msg["role"] not in ("user", "assistant"):
            raise HTTPException(
                status_code=400,
                detail=f"Message at index {i} has invalid role '{msg['role']}'. Must be 'user' or 'assistant'.",
            )

    try:
        agent_response = handle_chat_request(request.messages)
        return agent_response.model_dump()
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    traceback.print_exc()
    return JSONResponse(status_code=500, content={"detail": str(exc)})