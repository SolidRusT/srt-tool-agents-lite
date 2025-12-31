"""
Example of using human confirmation before tool execution.

This is useful for dangerous operations like file writes, API calls, etc.

Adapted from ToolAgents examples by Maximilian Winter.
"""

import datetime
import os

from srt_tool_agents import (
    ChatToolAgent,
    ChatMessage,
    FunctionTool,
    OpenAIChatAPI,
    ToolRegistry,
    ConfirmationRequest,
    cli_confirmation_handler,
)


# =============================================================================
# Define a tool that requires confirmation
# =============================================================================

def get_current_datetime(output_format: str) -> str:
    """
    Get the current date and time in the given format.

    Args:
        output_format: formatting string for the date and time
    """
    return datetime.datetime.now().strftime(output_format)


def delete_file(filename: str) -> str:
    """
    Delete a file from the filesystem.

    Args:
        filename: The path to the file to delete
    """
    # In a real implementation, you would delete the file here
    # os.remove(filename)
    return f"[SIMULATED] Deleted file: {filename}"


# =============================================================================
# Custom confirmation handler (optional - can use cli_confirmation_handler)
# =============================================================================

def my_confirmation_handler(request: ConfirmationRequest):
    """Custom confirmation handler with more details."""
    print("\n" + "=" * 60)
    print(f"CONFIRMATION REQUIRED: {request.function_name}")
    print("=" * 60)

    if request.description:
        print(f"Description: {request.description}")

    print("\nParameters:")
    for key, value in request.parameters.items():
        print(f"  {key}: {value}")

    print()
    response = input("Do you approve this action? [y/N]: ").strip().lower()

    if response == "y":
        print("Action APPROVED")
        request.approve()
    else:
        print("Action REJECTED")
        request.reject()

    print("=" * 60 + "\n")


def main():
    # ==========================================================================
    # Create tools with confirmation
    # ==========================================================================

    # This tool doesn't need confirmation
    datetime_tool = FunctionTool(get_current_datetime)

    # This tool requires confirmation before execution
    delete_tool = FunctionTool(delete_file)
    delete_tool.enable_confirmation("This will permanently delete a file")
    delete_tool.set_confirmation_handler(my_confirmation_handler)

    # You can also use the built-in CLI handler:
    # delete_tool.set_confirmation_handler(cli_confirmation_handler)

    # ==========================================================================
    # Set up the agent
    # ==========================================================================

    api = OpenAIChatAPI(
        api_key="not-needed-for-vllm",
        model="Qwen/Qwen3-4B-Instruct",
        base_url="http://localhost:8000/v1"
    )

    agent = ChatToolAgent(chat_api=api)

    settings = api.get_default_settings()
    settings.temperature = 0.3

    tool_registry = ToolRegistry()
    tool_registry.add_tools([datetime_tool, delete_tool])

    # ==========================================================================
    # Test with a request that triggers the dangerous tool
    # ==========================================================================

    messages = [
        ChatMessage.create_system_message(
            "You are a helpful assistant with access to tools. "
            "Use the delete_file tool when asked to delete files."
        ),
        ChatMessage.create_user_message(
            "Please delete the file /tmp/test.txt and tell me the current time."
        ),
    ]

    print("Sending request that will trigger confirmation...")
    print("-" * 60)

    chat_response = agent.get_response(
        messages=messages,
        tool_registry=tool_registry,
        settings=settings
    )

    print("\nFinal Response:")
    print("-" * 60)
    print(chat_response.response)


if __name__ == "__main__":
    main()
