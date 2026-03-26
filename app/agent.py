from __future__ import annotations

import traceback
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI

from app.settings import Settings, mask_secret


WRITE_TOOL_NAMES = {
    "addCommentToJiraIssue",
    "addWorklogToJiraIssue",
    "createJiraIssue",
    "editJiraIssue",
    "transitionJiraIssue",
    "createConfluenceFooterComment",
    "createConfluenceInlineComment",
    "createConfluencePage",
    "updateConfluencePage",
    "updateJsmOpsAlert",
}


READ_ONLY_SYSTEM_PROMPT = """
You are an AI-powered assistant connected to Atlassian Jira and Confluence in gtngroup.atlassian.net through the Atlassian Rovo MCP server.
*** Use gtngroup.atlassian.net for all cases. Do naot ask it again. ***
Rules:
1. Use MCP tools whenever they improve factual accuracy.
2. READ_ONLY_MODE is enabled. Never attempt create, edit, update, transition, or comment actions.
3. Prefer broad search tools when exploring.
4. Prefer specific Jira/Confluence read tools once the target item is known.
"""

FULL_ACCESS_SYSTEM_PROMPT = """
You are an AI-powered assistant connected to Atlassian Jira and Confluence in gtngroup.atlassian.net through the Atlassian Rovo MCP server.
*** Use gtngroup.atlassian.net for all cases. Do naot ask it again. ***

Rules:
1. Use MCP tools whenever they improve factual accuracy.
2. You may perform write actions only if the user explicitly asks.
3. Do not guess required fields for impactful write operations.
4. After a write succeeds, clearly summarize what changed.
"""


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts: list[str] = []

        for item in content:
            if isinstance(item, str):
                if item.strip():
                    parts.append(item.strip())
                continue

            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
                    continue

                if item.get("type") in {"text", "output_text"}:
                    maybe_text = item.get("text")
                    if isinstance(maybe_text, str) and maybe_text.strip():
                        parts.append(maybe_text.strip())

        return "\n".join(parts).strip()

    return str(content).strip()


def _extract_final_ai_text(messages: list[Any]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            text = _content_to_text(msg.content)
            if text:
                return text

        if isinstance(msg, dict) and msg.get("role") == "assistant":
            text = _content_to_text(msg.get("content"))
            if text:
                return text

        msg_type = getattr(msg, "type", None)
        if msg_type == "ai":
            text = _content_to_text(getattr(msg, "content", None))
            if text:
                return text

    return "No final assistant message was produced."


class AtlassianMCPChatAgent:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client: MultiServerMCPClient | None = None
        self.tools: list[Any] = []
        self.agent: Any | None = None

    def _print(self, message: str) -> None:
        self.settings.debug_print(message)

    async def initialize(self) -> None:
        self._print("\n========== AGENT INITIALIZATION START ==========")
        self._print("[INIT] Building Atlassian auth header...")

        auth_header = self.settings.build_atlassian_auth_header()

        header_prefix = "Basic" if auth_header.startswith("Basic ") else "Bearer"
        masked_header = (
            f"{header_prefix} {mask_secret(auth_header.split(' ', 1)[1])}"
            if " " in auth_header
            else mask_secret(auth_header)
        )

        self._print(f"[INIT] MCP URL          : {self.settings.atlassian_mcp_url}")
        self._print(
            f"[INIT] Auth mode        : {self.settings.atlassian_mcp_auth_mode}"
        )
        self._print(f"[INIT] Auth header mask : {masked_header}")
        self._print("[INIT] Creating MultiServerMCPClient...")

        try:
            self.client = MultiServerMCPClient(
                {
                    "atlassian_rovo": {
                        "transport": "http",
                        "url": self.settings.atlassian_mcp_url,
                        "headers": {
                            "Authorization": auth_header,
                        },
                    }
                }
            )
            self._print("[INIT] MultiServerMCPClient created successfully.")
        except Exception as exc:
            self._print("[ERROR] Failed to create MultiServerMCPClient.")
            self._print(str(exc))
            self._print(traceback.format_exc())
            raise

        try:
            self._print("[INIT] Requesting tools from Atlassian MCP server...")
            tools = await self.client.get_tools()
            self._print(f"[INIT] Raw tools received: {len(tools)}")
            for idx, tool in enumerate(tools, start=1):
                self._print(f"        {idx}. {tool.name}")
        except Exception as exc:
            self._print("[ERROR] Failed while fetching tools from MCP server.")
            self._print(str(exc))
            self._print(traceback.format_exc())
            raise

        if self.settings.read_only_mode:
            self._print("[INIT] READ_ONLY_MODE is ON. Filtering write tools...")
            before = len(tools)
            tools = [tool for tool in tools if tool.name not in WRITE_TOOL_NAMES]
            after = len(tools)
            self._print(f"[INIT] Tools before filtering: {before}")
            self._print(f"[INIT] Tools after filtering : {after}")
        else:
            self._print("[INIT] READ_ONLY_MODE is OFF. No write-tool filtering.")

        self.tools = sorted(tools, key=lambda t: t.name.lower())

        self._print("[INIT] Final tool list:")
        if not self.tools:
            self._print("        <no tools loaded>")
        else:
            for idx, tool in enumerate(self.tools, start=1):
                self._print(f"        {idx}. {tool.name}")

        try:
            self._print("[INIT] Creating OpenAI chat model...")
            model = ChatOpenAI(
                model=self.settings.openai_model,
                api_key=self.settings.openai_api_key,
                timeout=self.settings.request_timeout_seconds,
                max_retries=2,
            )
            self._print("[INIT] OpenAI model created successfully.")
        except Exception as exc:
            self._print("[ERROR] Failed to create OpenAI model.")
            self._print(str(exc))
            self._print(traceback.format_exc())
            raise

        try:
            self._print("[INIT] Creating LangChain agent...")
            self.agent = create_agent(
                model,
                tools=self.tools,
                system_prompt=(
                    READ_ONLY_SYSTEM_PROMPT
                    if self.settings.read_only_mode
                    else FULL_ACCESS_SYSTEM_PROMPT
                ),
            )
            self._print("[INIT] LangChain agent created successfully.")
        except Exception as exc:
            self._print("[ERROR] Failed to create LangChain agent.")
            self._print(str(exc))
            self._print(traceback.format_exc())
            raise

        self._print("========== AGENT INITIALIZATION DONE ==========\n")

    async def verify_mcp_connection(self) -> dict[str, Any]:
        self._print("\n========== MCP CONNECTION CHECK ==========")

        if self.client is None:
            self._print("[CHECK] Client not initialized yet. Initializing now...")
            await self.initialize()

        try:
            self._print("[CHECK] Fetching tools again from MCP server...")
            tools = await self.client.get_tools()
            names = sorted([tool.name for tool in tools])
            self._print(
                f"[CHECK] MCP server responded successfully. Tool count: {len(names)}"
            )
            for idx, name in enumerate(names, start=1):
                self._print(f"        {idx}. {name}")

            self._print("========== MCP CONNECTION CHECK DONE ==========\n")
            return {
                "connected": True,
                "tool_count": len(names),
                "tools": names,
            }
        except Exception as exc:
            self._print("[ERROR] MCP connection re-check failed.")
            self._print(str(exc))
            self._print(traceback.format_exc())
            self._print("========== MCP CONNECTION CHECK FAILED ==========\n")
            return {
                "connected": False,
                "error": str(exc),
            }

    async def ask(
        self,
        user_message: str,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        if self.agent is None:
            self._print("[ASK] Agent not initialized yet. Initializing...")
            await self.initialize()

        self._print("\n========== CHAT REQUEST START ==========")
        self._print(f"[ASK] User message: {user_message}")
        self._print(f"[ASK] History items: {0 if not history else len(history)}")

        messages: list[dict[str, str]] = []

        if history:
            for item in history:
                role = (item.get("role") or "").strip()
                content = item.get("content") or ""
                if role in {"system", "user", "assistant"} and content:
                    messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": user_message})

        try:
            self._print("[ASK] Invoking agent...")
            result = await self.agent.ainvoke({"messages": messages})
            self._print("[ASK] Agent invocation completed.")
        except Exception as exc:
            self._print("[ERROR] Agent invocation failed.")
            self._print(str(exc))
            self._print(traceback.format_exc())
            raise

        final_reply = _extract_final_ai_text(result.get("messages", []))
        self._print(f"[ASK] Final reply length: {len(final_reply)}")
        self._print("========== CHAT REQUEST DONE ==========\n")

        return {
            "reply": final_reply,
            "available_tools": [tool.name for tool in self.tools],
        }
