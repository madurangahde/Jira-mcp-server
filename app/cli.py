from __future__ import annotations

import asyncio

from app.agent import AtlassianMCPChatAgent
from app.settings import get_settings


async def main() -> None:
    settings = get_settings()
    agent = AtlassianMCPChatAgent(settings)
    await agent.initialize()

    history: list[dict[str, str]] = []

    print("Connected to Atlassian Rovo MCP.")
    print(f"Read-only mode: {settings.read_only_mode}")
    print("Loaded tools:")
    for tool_name in [tool.name for tool in agent.tools]:
        print(f"  - {tool_name}")

    print("\nType 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        result = await agent.ask(user_input, history=history)
        reply = result["reply"]

        print(f"\nAssistant: {reply}\n")

        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    asyncio.run(main())
