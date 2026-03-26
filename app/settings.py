from __future__ import annotations

import base64
from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def mask_secret(value: str | None, keep: int = 4) -> str:
    if not value:
        return "<empty>"
    if len(value) <= keep * 2:
        return "*" * len(value)
    return f"{value[:keep]}...{value[-keep:]}"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    openai_api_key: str
    openai_model: str = "gpt-4.1-mini"

    atlassian_mcp_url: str = "https://mcp.atlassian.com/v1/mcp"
    atlassian_mcp_auth_mode: Literal["basic", "bearer"] = "basic"

    atlassian_email: str | None = None
    atlassian_api_token: str | None = None
    atlassian_service_token: str | None = None

    read_only_mode: bool = True
    request_timeout_seconds: int = 60
    debug_prints: bool = True

    @model_validator(mode="after")
    def validate_auth_config(self) -> "Settings":
        if self.atlassian_mcp_auth_mode == "basic":
            if not self.atlassian_email:
                raise ValueError(
                    "ATLASSIAN_EMAIL is required when ATLASSIAN_MCP_AUTH_MODE=basic"
                )
            if not self.atlassian_api_token:
                raise ValueError(
                    "ATLASSIAN_API_TOKEN is required when ATLASSIAN_MCP_AUTH_MODE=basic"
                )

        elif self.atlassian_mcp_auth_mode == "bearer":
            if not self.atlassian_service_token:
                raise ValueError(
                    "ATLASSIAN_SERVICE_TOKEN is required when ATLASSIAN_MCP_AUTH_MODE=bearer"
                )

        return self

    def build_atlassian_auth_header(self) -> str:
        if self.atlassian_mcp_auth_mode == "basic":
            raw = f"{self.atlassian_email}:{self.atlassian_api_token}".encode("utf-8")
            encoded = base64.b64encode(raw).decode("ascii")
            return f"Basic {encoded}"

        return f"Bearer {self.atlassian_service_token}"

    def debug_print(self, message: str) -> None:
        if self.debug_prints:
            print(message, flush=True)

    def print_debug_summary(self) -> None:
        self.debug_print("========== SETTINGS LOADED ==========")
        self.debug_print(f"OPENAI_MODEL              = {self.openai_model}")
        self.debug_print(f"ATLASSIAN_MCP_URL         = {self.atlassian_mcp_url}")
        self.debug_print(f"ATLASSIAN_MCP_AUTH_MODE   = {self.atlassian_mcp_auth_mode}")
        self.debug_print(f"READ_ONLY_MODE            = {self.read_only_mode}")
        self.debug_print(f"REQUEST_TIMEOUT_SECONDS   = {self.request_timeout_seconds}")
        self.debug_print(f"DEBUG_PRINTS              = {self.debug_prints}")

        if self.atlassian_mcp_auth_mode == "basic":
            self.debug_print(f"ATLASSIAN_EMAIL           = {self.atlassian_email}")
            self.debug_print(
                f"ATLASSIAN_API_TOKEN       = {mask_secret(self.atlassian_api_token)}"
            )
        else:
            self.debug_print(
                f"ATLASSIAN_SERVICE_TOKEN   = {mask_secret(self.atlassian_service_token)}"
            )

        self.debug_print(
            f"OPENAI_API_KEY            = {mask_secret(self.openai_api_key)}"
        )
        self.debug_print("=====================================")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.print_debug_summary()
    return settings
