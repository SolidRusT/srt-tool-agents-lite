"""
Example of using ChatToolAgent with OpenAI-compatible API (like vLLM).

This example demonstrates:
- Creating an OpenAI-compatible API connection
- Setting up tools with ToolRegistry
- Getting responses with automatic tool calling

Adapted from ToolAgents examples by Maximilian Winter.
"""

import os
from copy import copy

from srt_tool_agents import (
    ChatToolAgent,
    ChatMessage,
    OpenAIChatAPI,
    ToolRegistry,
)

from example_tools import (
    calculator_function_tool,
    current_datetime_function_tool,
    get_weather_function_tool,
)


def main():
    # ==========================================================================
    # Configure the API provider
    # ==========================================================================

    # Option 1: Local vLLM server
    api = OpenAIChatAPI(
        api_key="not-needed-for-vllm",
        model="Qwen/Qwen3-4B-Instruct",
        base_url="http://localhost:8000/v1"
    )

    # Option 2: OpenAI API
    # api = OpenAIChatAPI(
    #     api_key=os.getenv("OPENAI_API_KEY"),
    #     model="gpt-4o-mini"
    # )

    # Option 3: OpenRouter
    # api = OpenAIChatAPI(
    #     api_key=os.getenv("OPENROUTER_API_KEY"),
    #     model="mistralai/ministral-8b-2512",
    #     base_url="https://openrouter.ai/api/v1"
    # )

    # ==========================================================================
    # Create the agent and configure settings
    # ==========================================================================

    agent = ChatToolAgent(chat_api=api)

    settings = api.get_default_settings()
    settings.temperature = 0.3
    settings.top_p = 0.9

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
    # Create messages and get response
    # ==========================================================================

    messages = [
        ChatMessage.create_system_message(
            "You are a helpful assistant with access to tools. "
            "Use the available tools to answer the user's questions."
        ),
        ChatMessage.create_user_message(
            "Perform all the following tasks: "
            "1. Get the current weather in celsius for London, New York, and the North Pole. "
            "2. Calculate: 42 * 42, 74 + 26, and 96 / 8. "
            "3. Get the current date and time in format: %Y-%m-%d %H:%M:%S."
        ),
    ]

    print("Sending request to agent...")
    print("-" * 60)

    chat_response = agent.get_response(
        messages=copy(messages),
        tool_registry=tool_registry,
        settings=settings
    )

    print(chat_response.response)
    print("-" * 60)
    print(f"Total messages in response: {len(chat_response.messages)}")


if __name__ == "__main__":
    main()
