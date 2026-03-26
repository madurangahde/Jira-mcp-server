from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from app.agent import AtlassianMCPChatAgent
from app.settings import get_settings

settings = get_settings()
agent_service = AtlassianMCPChatAgent(settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await agent_service.initialize()
    app.state.agent_service = agent_service
    yield


app = FastAPI(
    title="Atlassian MCP + OpenAI Agent",
    version="1.0.0",
    lifespan=lifespan,
)


class HistoryItem(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    history: list[HistoryItem] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str
    available_tools: list[str]
    read_only_mode: bool


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "read_only_mode": settings.read_only_mode,
        "mcp_url": settings.atlassian_mcp_url,
        "auth_mode": settings.atlassian_mcp_auth_mode,
    }


@app.get("/tools")
async def tools(request: Request) -> dict:
    svc: AtlassianMCPChatAgent = request.app.state.agent_service
    return {
        "count": len(svc.tools),
        "tools": [tool.name for tool in svc.tools],
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    svc: AtlassianMCPChatAgent = request.app.state.agent_service

    try:
        result = await svc.ask(
            user_message=payload.message,
            history=[item.model_dump() for item in payload.history],
        )
        return ChatResponse(
            reply=result["reply"],
            available_tools=result["available_tools"],
            read_only_mode=settings.read_only_mode,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
