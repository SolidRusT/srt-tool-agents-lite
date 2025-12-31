"""
srt-tool-agents-lite - Minimal fork of ToolAgents for OpenAI-compatible function calling.

A lightweight framework for creating function-calling agents with vLLM and any
OpenAI-compatible endpoint.

Based on ToolAgents by Maximilian Winter (https://github.com/Maximilian-Winter/ToolAgents)
"""

from .function_tool import (
    FunctionTool,
    AsyncFunctionTool,
    ToolRegistry,
    BaseProcessor,
    PreProcessor,
    PostProcessor,
    ConfirmationRequest,
    ConfirmationState,
    cli_confirmation_handler,
)
from .agents import (
    ChatToolAgent,
    AsyncChatToolAgent,
    ChatResponse,
    ChatResponseChunk,
)
from .messages import (
    ChatMessage,
    ChatMessageRole,
    TextContent,
    ToolCallContent,
    ToolCallResultContent,
)
from .provider import (
    OpenAIChatAPI,
    AsyncOpenAIChatAPI,
    ChatAPIProvider,
    AsyncChatAPIProvider,
    ProviderSettings,
    StreamingChatMessage,
)

__version__ = "0.1.0"
__author__ = "SolidRusT Networks, Maximilian Winter"

__all__ = [
    # Function tools
    "FunctionTool",
    "AsyncFunctionTool",
    "ToolRegistry",
    "BaseProcessor",
    "PreProcessor",
    "PostProcessor",
    "ConfirmationRequest",
    "ConfirmationState",
    "cli_confirmation_handler",
    # Agents
    "ChatToolAgent",
    "AsyncChatToolAgent",
    "ChatResponse",
    "ChatResponseChunk",
    # Messages
    "ChatMessage",
    "ChatMessageRole",
    "TextContent",
    "ToolCallContent",
    "ToolCallResultContent",
    # Providers
    "OpenAIChatAPI",
    "AsyncOpenAIChatAPI",
    "ChatAPIProvider",
    "AsyncChatAPIProvider",
    "ProviderSettings",
    "StreamingChatMessage",
]
