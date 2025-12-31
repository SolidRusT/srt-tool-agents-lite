"""
Chat agents for tool-calling workflows.
Adapted from ToolAgents by Maximilian Winter.
"""

import datetime
import uuid
from types import NoneType
from typing import Any, AsyncGenerator, Generator, List, Optional

from pydantic import BaseModel, Field

from ..function_tool import ToolRegistry
from ..messages.chat_message import (
    ChatMessage,
    ChatMessageRole,
    ToolCallResultContent,
)
from ..provider.llm_provider import (
    AsyncChatAPIProvider,
    ChatAPIProvider,
    ProviderSettings,
    StreamingChatMessage,
)


class ChatResponse(BaseModel):
    """Represents an agent chat response."""

    messages: List[ChatMessage] = Field(
        default_factory=list, description="List of chat messages."
    )
    response: str = Field(
        default_factory=str, description="Final response from the agent."
    )


class ChatResponseChunk(BaseModel):
    """Represents an agent chat response chunk."""

    chunk: str = Field(
        default_factory=str, description="Response chunk from the agent."
    )
    has_tool_call: bool = Field(
        default_factory=bool, description="Whether the chunk has a tool call."
    )
    tool_call: dict[str, Any] | None = Field(
        default_factory=NoneType, description="Tool call data."
    )
    has_tool_call_result: bool = Field(
        default_factory=bool, description="Whether the chunk has a tool call result."
    )
    tool_call_result: dict[str, Any] = Field(
        default_factory=NoneType, description="The result of the tool call."
    )
    finished: bool = Field(
        default_factory=bool, description="Whether the response has been completed."
    )
    finished_response: ChatResponse = Field(
        default_factory=ChatResponse,
        description="Finished response object from the agent.",
    )

    def get_tool_name(self) -> str | None:
        if self.has_tool_call and "tool_call_name" in self.tool_call:
            return self.tool_call["tool_call_name"]
        return None

    def get_tool_arguments(self) -> dict[str, Any] | None:
        if self.has_tool_call and "tool_call_arguments" in self.tool_call:
            return self.tool_call["tool_call_arguments"]
        return None

    def get_tool_results(self) -> str | None:
        if self.has_tool_call_result and "tool_call_result" in self.tool_call_result:
            return self.tool_call_result["tool_call_result"]
        return None


class ChatToolAgent:
    """
    Agent that handles tool-calling workflows with an LLM.

    Args:
        chat_api: The chat API provider to use.
        log_output: Whether to log input/output for debugging.
    """

    def __init__(
        self,
        chat_api: ChatAPIProvider,
        log_output: bool = False,
    ):
        self.chat_api = chat_api
        self.log_output = log_output
        self.last_messages_buffer: list[ChatMessage] = []
        self.tool_registry = ToolRegistry()
        self.last_response_has_tool_calls = False

    def get_default_settings(self):
        return self.chat_api.get_default_settings()

    def step(
        self,
        messages: List[ChatMessage],
        tool_registry: ToolRegistry = None,
        settings: Optional[Any] = None,
        reset_last_messages_buffer: bool = True,
    ) -> ChatMessage:
        """
        Performs a single step of interaction with the chat API.

        Args:
            messages: List of message dictionaries.
            tool_registry: Optional ToolRegistry containing available tools.
            settings: Optional settings for the API call.
            reset_last_messages_buffer: Whether to reset the message buffer.

        Returns:
            The response ChatMessage.
        """
        if tool_registry is None:
            tool_registry = ToolRegistry()

        if reset_last_messages_buffer:
            self.last_messages_buffer = []

        self.tool_registry = tool_registry
        tools = [tool for tool in tool_registry.tools.values()]

        if self.log_output:
            print(
                "Step Input Messages:",
                "\n".join([msg.model_dump_json(indent=4) for msg in messages]),
            )

        result = self.chat_api.get_response(messages, settings=settings, tools=tools)

        if self.log_output:
            print("Step Output Message:", result.model_dump_json(indent=4))

        return result

    def stream_step(
        self,
        messages: List[ChatMessage],
        tool_registry: ToolRegistry = None,
        settings: Optional[Any] = None,
        reset_last_messages_buffer: bool = True,
    ) -> Generator[StreamingChatMessage, None, None]:
        """
        Performs a single streaming step of interaction with the chat API.

        Args:
            messages: List of message dictionaries.
            tool_registry: Optional ToolRegistry containing available tools.
            settings: Optional settings for the API call.
            reset_last_messages_buffer: Whether to reset the message buffer.

        Yields:
            Streaming chat message chunks.
        """
        if tool_registry is None:
            tool_registry = ToolRegistry()

        if reset_last_messages_buffer:
            self.last_messages_buffer = []

        self.tool_registry = tool_registry
        tools = [tool for tool in tool_registry.tools.values()]

        if self.log_output:
            print(
                "Streaming Step Input Messages:",
                "\n".join([msg.model_dump_json(indent=4) for msg in messages]),
            )

        final_chunk = None
        for chunk in self.chat_api.get_streaming_response(
            messages, settings=settings, tools=tools
        ):
            yield chunk
            if chunk.get_finished():
                final_chunk = chunk

        if self.log_output and final_chunk is not None:
            print("Streaming Step Final Chunk:", final_chunk.model_dump_json(indent=4))

    def get_response(
        self,
        messages: List[ChatMessage],
        tool_registry: ToolRegistry = None,
        settings: Optional[Any] = None,
        reset_last_messages_buffer: bool = True,
    ) -> ChatResponse:
        """
        Gets a complete response from the chat API, handling any tool calls.

        Args:
            messages: List of message dictionaries.
            tool_registry: Optional ToolRegistry containing available tools.
            settings: Optional settings for the API call.
            reset_last_messages_buffer: Whether to reset the message buffer.

        Returns:
            The final ChatResponse.
        """
        if reset_last_messages_buffer:
            self.last_response_has_tool_calls = False

        result = self.step(
            messages, tool_registry, settings, reset_last_messages_buffer
        )

        if result.contains_tool_call():
            self.last_response_has_tool_calls = True
            self.handle_function_calling_response(result, messages)
            return self.get_response(
                messages=messages,
                tool_registry=tool_registry,
                settings=settings,
                reset_last_messages_buffer=False,
            )
        else:
            self.last_messages_buffer.append(result)
            return ChatResponse(
                messages=self.last_messages_buffer, response=result.get_as_text()
            )

    def get_streaming_response(
        self,
        messages: List[ChatMessage],
        tool_registry: ToolRegistry = None,
        settings: Optional[Any] = None,
        reset_last_messages_buffer: bool = True,
    ) -> Generator[ChatResponseChunk, None, None]:
        """
        Gets a streaming response from the chat API, handling any tool calls.

        Args:
            messages: List of message dictionaries.
            tool_registry: Optional ToolRegistry containing available tools.
            settings: Optional settings for the API call.
            reset_last_messages_buffer: Whether to reset the message buffer.

        Yields:
            Response chunks.
        """
        if reset_last_messages_buffer:
            self.last_response_has_tool_calls = False

        if tool_registry is None:
            tool_registry = ToolRegistry()

        if reset_last_messages_buffer:
            self.last_messages_buffer = []

        self.tool_registry = tool_registry
        has_tool_call = False
        tool_call = None
        finished_message = None

        for chunk in self.stream_step(
            messages=messages,
            tool_registry=tool_registry,
            settings=settings,
            reset_last_messages_buffer=reset_last_messages_buffer,
        ):
            if chunk.get_finished():
                finished_message = chunk.get_finished_chat_message()
            yield ChatResponseChunk(
                chunk=chunk.chunk,
                has_tool_call=chunk.is_tool_call,
                tool_call=chunk.tool_call,
                finished=False,
            )
            has_tool_call = chunk.is_tool_call
            tool_call = chunk.tool_call

        if finished_message.contains_tool_call():
            self.last_response_has_tool_calls = True
            self.handle_function_calling_response(finished_message, messages)
            tool_calls = messages[-2].get_tool_calls()
            tool_call_results = messages[-1].get_tool_call_results()
            for tc, tc_result in zip(tool_calls, tool_call_results):
                yield ChatResponseChunk(
                    has_tool_call=True,
                    tool_call=tc.model_dump(),
                    has_tool_call_result=True,
                    tool_call_result=tc_result.model_dump(),
                )

            yield from self.get_streaming_response(
                messages=messages,
                tool_registry=tool_registry,
                settings=settings,
                reset_last_messages_buffer=False,
            )
        else:
            self.last_messages_buffer.append(finished_message)
            yield ChatResponseChunk(
                chunk="",
                finished=True,
                has_tool_call=has_tool_call,
                tool_call=tool_call,
                finished_response=ChatResponse(
                    messages=self.last_messages_buffer,
                    response=finished_message.get_as_text(),
                ),
            )

    def get_last_response(self) -> ChatResponse:
        return ChatResponse(
            messages=self.last_messages_buffer,
            response=self.last_messages_buffer[-1].get_as_text(),
        )

    def handle_function_calling_response(
        self,
        chat_message: ChatMessage,
        current_messages: List[ChatMessage],
    ) -> None:
        """
        Handles the response containing function calls by executing tools.

        Args:
            chat_message: The chat message containing tool calls.
            current_messages: List of current conversation messages.
        """
        tool_calls = chat_message.get_tool_calls()
        content = []
        for tool_call in tool_calls:
            tool_name = tool_call.tool_call_name
            tool = self.tool_registry.get_tool(tool_name)

            if tool:
                call_parameters = tool_call.tool_call_arguments
                output = tool.execute(call_parameters)
                content.append(
                    ToolCallResultContent(
                        tool_call_result_id=str(uuid.uuid4()),
                        tool_call_id=tool_call.tool_call_id,
                        tool_call_name=tool_call.tool_call_name,
                        tool_call_result=str(output),
                    )
                )
        tool_message = ChatMessage(
            id=str(uuid.uuid4()),
            role=ChatMessageRole.Tool,
            content=content,
            created_at=datetime.datetime.now(),
            updated_at=datetime.datetime.now(),
        )
        self.last_messages_buffer.append(chat_message)
        current_messages.append(chat_message)
        self.last_messages_buffer.append(tool_message)
        current_messages.append(tool_message)


class AsyncChatToolAgent:
    """
    Async agent that handles tool-calling workflows with an LLM.

    Args:
        chat_api: The async chat API provider to use.
        debug_output: Whether to log debug output.
    """

    def __init__(self, chat_api: AsyncChatAPIProvider, debug_output: bool = False):
        self.chat_api = chat_api
        self.debug_output = debug_output
        self.last_messages_buffer: list[ChatMessage] = []
        self.tool_registry = ToolRegistry()
        self.last_response_has_tool_calls = False

    def get_default_settings(self):
        return self.chat_api.get_default_settings()

    async def step(
        self,
        messages: List[ChatMessage],
        tool_registry: ToolRegistry = None,
        settings: Optional[Any] = None,
        reset_last_messages_buffer: bool = True,
    ) -> ChatMessage:
        """Performs a single step of interaction with the chat API."""
        if tool_registry is None:
            tool_registry = ToolRegistry()

        if reset_last_messages_buffer:
            self.last_messages_buffer = []

        self.tool_registry = tool_registry
        tools = [tool for tool in tool_registry.tools.values()]

        if self.debug_output:
            print(
                "Input messages:",
                "\n".join([msg.model_dump_json(indent=4) for msg in messages]),
            )

        result = await self.chat_api.get_response(
            messages, settings=settings, tools=tools
        )

        return result

    async def stream_step(
        self,
        messages: List[ChatMessage],
        tool_registry: ToolRegistry = None,
        settings: Optional[Any] = None,
        reset_last_messages_buffer: bool = True,
    ) -> AsyncGenerator[StreamingChatMessage, None]:
        """Performs a single streaming step of interaction with the chat API."""
        if tool_registry is None:
            tool_registry = ToolRegistry()

        if reset_last_messages_buffer:
            self.last_messages_buffer = []

        self.tool_registry = tool_registry
        tools = [tool for tool in tool_registry.tools.values()]

        if self.debug_output:
            print(
                "Input messages:",
                "\n".join(
                    [msg.model_dump_json(indent=4, exclude_none=True) for msg in messages]
                ),
            )

        async for chunk in await self.chat_api.get_streaming_response(
            messages, settings=settings, tools=tools
        ):
            yield chunk

    async def get_response(
        self,
        messages: List[ChatMessage],
        tool_registry: ToolRegistry = None,
        settings: Optional[Any] = None,
        reset_last_messages_buffer: bool = True,
    ) -> ChatResponse:
        """Gets a complete response from the chat API, handling any tool calls."""
        if reset_last_messages_buffer:
            self.last_response_has_tool_calls = False

        result = await self.step(
            messages, tool_registry, settings, reset_last_messages_buffer
        )

        if result.contains_tool_call():
            self.last_response_has_tool_calls = True
            await self.handle_function_calling_response(result, messages)
            return await self.get_response(
                messages=messages,
                tool_registry=tool_registry,
                settings=settings,
                reset_last_messages_buffer=False,
            )
        else:
            self.last_messages_buffer.append(result)
            return ChatResponse(
                messages=self.last_messages_buffer, response=result.get_as_text()
            )

    async def get_streaming_response(
        self,
        messages: List[ChatMessage],
        tool_registry: ToolRegistry = None,
        settings: Optional[Any] = None,
        reset_last_messages_buffer: bool = True,
    ) -> AsyncGenerator[ChatResponseChunk, None]:
        """Gets a streaming response from the chat API, handling any tool calls."""
        if reset_last_messages_buffer:
            self.last_response_has_tool_calls = False

        if tool_registry is None:
            tool_registry = ToolRegistry()

        if reset_last_messages_buffer:
            self.last_messages_buffer = []

        self.tool_registry = tool_registry
        finished_message = None
        has_tool_call = False
        tool_call = None

        async for chunk in self.stream_step(
            messages=messages,
            tool_registry=tool_registry,
            settings=settings,
            reset_last_messages_buffer=reset_last_messages_buffer,
        ):
            if chunk.get_finished():
                finished_message = chunk.get_finished_chat_message()
            yield ChatResponseChunk(
                chunk=chunk.chunk,
                has_tool_call=chunk.is_tool_call,
                tool_call=chunk.tool_call,
                finished=chunk.get_finished(),
            )
            tool_call = chunk.tool_call
            has_tool_call = chunk.is_tool_call

        if finished_message.contains_tool_call():
            self.last_response_has_tool_calls = True
            await self.handle_function_calling_response(finished_message, messages)
            tool_calls = messages[-2].get_tool_calls()
            tool_call_results = messages[-1].get_tool_call_results()
            for tc, tc_result in zip(tool_calls, tool_call_results):
                yield ChatResponseChunk(
                    has_tool_call=True,
                    tool_call=tc.model_dump(),
                    has_tool_call_result=True,
                    tool_call_result=tc_result.model_dump(),
                )

            async for chunk in self.get_streaming_response(
                messages=messages,
                tool_registry=tool_registry,
                settings=settings,
                reset_last_messages_buffer=False,
            ):
                yield chunk
        else:
            self.last_messages_buffer.append(finished_message)
            yield ChatResponseChunk(
                chunk="",
                finished=True,
                has_tool_call=has_tool_call,
                tool_call=tool_call,
                finished_response=ChatResponse(
                    messages=self.last_messages_buffer,
                    response=finished_message.get_as_text(),
                ),
            )

    def get_last_response(self) -> ChatResponse:
        return ChatResponse(
            messages=self.last_messages_buffer,
            response=self.last_messages_buffer[-1].get_as_text(),
        )

    async def handle_function_calling_response(
        self,
        chat_message: ChatMessage,
        current_messages: List[ChatMessage],
    ) -> None:
        """Handles the response containing function calls by executing tools."""
        tool_calls = chat_message.get_tool_calls()
        content = []
        for tool_call in tool_calls:
            tool_name = tool_call.tool_call_name
            tool = self.tool_registry.get_tool(tool_name)

            if tool:
                call_parameters = tool_call.tool_call_arguments
                output = await tool.execute_async(call_parameters)
                content.append(
                    ToolCallResultContent(
                        tool_call_result_id=str(uuid.uuid4()),
                        tool_call_id=tool_call.tool_call_id,
                        tool_call_name=tool_call.tool_call_name,
                        tool_call_result=str(output),
                    )
                )
        date = datetime.datetime.now()
        tool_message = ChatMessage(
            id=str(uuid.uuid4()),
            role=ChatMessageRole.Tool,
            content=content,
            created_at=date,
            updated_at=date,
        )
        self.last_messages_buffer.append(chat_message)
        current_messages.append(chat_message)
        self.last_messages_buffer.append(tool_message)
        current_messages.append(tool_message)
