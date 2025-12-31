"""
Example of using AsyncChatToolAgent for async tool-calling workflows.

This example demonstrates:
- Async API provider setup
- Async agent response handling
- Streaming responses

Adapted from ToolAgents examples by Maximilian Winter.
"""

import asyncio
import os

from srt_tool_agents import (
    AsyncChatToolAgent,
    AsyncOpenAIChatAPI,
    ChatMessage,
    ToolRegistry,
)

from example_tools import (
    calculator_function_tool,
    current_datetime_function_tool,
    get_weather_function_tool,
)


async def main():
    # ==========================================================================
    # Configure async API provider
    # ==========================================================================

    # vLLM or any OpenAI-compatible endpoint
    api = AsyncOpenAIChatAPI(
        api_key="not-needed-for-vllm",
        model="Qwen/Qwen3-4B-Instruct",
        base_url="http://localhost:8000/v1"
    )

    # ==========================================================================
    # Create async agent and configure settings
    # ==========================================================================

    agent = AsyncChatToolAgent(chat_api=api)

    settings = api.get_default_settings()
    settings.temperature = 0.45
    settings.top_p = 1.0

    # ==========================================================================
    # Register tools
    # ==========================================================================

    tools = [
        calculator_function_tool,
        current_datetime_function_tool,
        get_weather_function_tool,
    ]

    tool_registry = ToolRegistry()
    tool_registry.add_tools(tools)

    # ==========================================================================
    # Create messages
    # ==========================================================================

    messages = [
        ChatMessage.create_system_message(
            "You are a helpful assistant with tool calling capabilities. "
            "Only reply with a tool call if the function exists. "
            "Use JSON format to output your function calls. "
            "When you receive a tool call response, use the output to format "
            "an answer to the original user question."
        ),
        ChatMessage.create_user_message(
            "Get the weather in London and New York. "
            "Calculate 420 x 420 and retrieve the date and time "
            "in the format: %Y-%m-%d %H:%M:%S."
        ),
    ]

    # ==========================================================================
    # Get async response
    # ==========================================================================

    print("Sending async request to agent...")
    print("-" * 60)

    chat_response = await agent.get_response(
        messages=messages,
        settings=settings,
        tool_registry=tool_registry
    )

    print(chat_response.response.strip())
    print("-" * 60)


async def streaming_example():
    """Example of streaming responses."""

    api = AsyncOpenAIChatAPI(
        api_key="not-needed-for-vllm",
        model="Qwen/Qwen3-4B-Instruct",
        base_url="http://localhost:8000/v1"
    )

    agent = AsyncChatToolAgent(chat_api=api)
    settings = api.get_default_settings()

    tool_registry = ToolRegistry()
    tool_registry.add_tools([
        calculator_function_tool,
        current_datetime_function_tool,
    ])

    messages = [
        ChatMessage.create_user_message("What is 123 * 456?")
    ]

    print("Streaming response:")
    print("-" * 60)

    async for chunk in agent.get_streaming_response(
        messages=messages,
        tool_registry=tool_registry,
        settings=settings
    ):
        if chunk.chunk:
            print(chunk.chunk, end="", flush=True)
        if chunk.has_tool_call and chunk.get_tool_name():
            print(f"\n[Tool: {chunk.get_tool_name()}]", end="")
        if chunk.has_tool_call_result:
            print(f"\n[Result: {chunk.get_tool_results()}]", end="")
        if chunk.finished:
            print("\n[Done]")

    print("-" * 60)


if __name__ == "__main__":
    print("=" * 60)
    print("Async Agent Example")
    print("=" * 60)
    asyncio.run(main())

    print("\n")
    print("=" * 60)
    print("Streaming Example")
    print("=" * 60)
    asyncio.run(streaming_example())
