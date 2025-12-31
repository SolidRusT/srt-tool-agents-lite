"""
Chat message types for universal message representation.
Adapted from ToolAgents by Maximilian Winter.
"""

import base64
import datetime
import json
import uuid
from enum import Enum
from os import PathLike
from typing import Any, Dict, List, Union

import httpx
from pydantic import BaseModel, Field


class ChatMessageRole(str, Enum):
    """Enum representing the role of a chat message sender."""

    System = "system"
    User = "user"
    Assistant = "assistant"
    Tool = "tool"
    Custom = "custom"


class ContentType(str, Enum):
    """Enum representing the type of content in a message."""

    Text = "text"
    Binary = "binary"
    ToolCall = "tool_call"
    ToolCallResult = "tool_call_result"


class BinaryStorageType(str, Enum):
    """Enum representing the storage method for binary content."""

    Url = "url"
    Base64 = "base64"


class ContentBase(BaseModel):
    """Base class for all content models."""

    type: ContentType = Field(..., description="The type of content.")
    additional_fields: Dict[str, Any] = Field(
        default_factory=dict, description="Additional fields for the content."
    )


class TextContent(ContentBase):
    """Model for text-based content."""

    type: ContentType = Field(
        default=ContentType.Text,
        description="The content type, always 'text' for TextContent.",
    )
    content: str = Field(..., description="The text content.")


class BinaryContent(ContentBase):
    """Model for binary content (images, etc.)."""

    type: ContentType = Field(
        default=ContentType.Binary,
        description="The content type, always 'binary' for BinaryContent.",
    )
    storage_type: BinaryStorageType = Field(
        ..., description="The storage type for the binary content."
    )
    mime_type: str = Field(..., description="The MIME type of the binary content.")
    content: str = Field(..., description="The binary content (base64 or URL).")


class ToolCallContent(ContentBase):
    """Model for representing a tool call within a chat message."""

    type: ContentType = Field(
        default=ContentType.ToolCall,
        description="The content type, always 'tool_call' for ToolCallContent.",
    )
    tool_call_id: str = Field(..., description="Unique identifier for the tool call.")
    tool_call_name: str = Field(..., description="The name of the tool to be called.")
    tool_call_arguments: Union[Dict[str, Any], None] = Field(
        ..., description="Arguments for the tool call."
    )

    def get_as_text(self) -> str:
        result = f"Tool Use: {self.tool_call_name}\n"
        result += f"Tool Arguments: {json.dumps(self.tool_call_arguments)}"
        return result


class ToolCallResultContent(ContentBase):
    """Model for representing the result of a tool call."""

    type: ContentType = Field(
        default=ContentType.ToolCallResult,
        description="The content type, always 'tool_call_result'.",
    )
    tool_call_result_id: str = Field(
        ..., description="Unique identifier for the tool call result."
    )
    tool_call_id: str = Field(
        ..., description="Unique identifier for the corresponding tool call."
    )
    tool_call_name: str = Field(
        ..., description="The name of the tool that produced the result."
    )
    tool_call_result: str = Field(..., description="The result data from the tool call.")

    def get_as_text(self) -> str:
        result = f"Tool Use: {self.tool_call_name}\n"
        result += f"Tool Result: {self.tool_call_result}"
        return result


class ChatMessage(BaseModel):
    """Model representing a chat message in the messaging protocol."""

    id: str = Field(..., description="Unique identifier for the chat message.")
    role: ChatMessageRole = Field(
        ..., description="The role of the message sender."
    )
    content: List[
        Union[TextContent, BinaryContent, ToolCallContent, ToolCallResultContent]
    ] = Field(..., description="A list of content objects that comprise the message.")
    created_at: datetime.datetime = Field(
        ..., description="The creation date of the chat message."
    )
    updated_at: datetime.datetime = Field(
        ..., description="The last update date of the chat message."
    )
    additional_fields: Dict[str, Any] = Field(
        default_factory=dict, description="Additional fields for the chat message."
    )
    additional_information: Dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata."
    )

    @staticmethod
    def create_system_message(message: str) -> "ChatMessage":
        date = datetime.datetime.now()
        return ChatMessage(
            id=str(uuid.uuid4()),
            role=ChatMessageRole.System,
            content=[TextContent(content=message)],
            created_at=date,
            updated_at=date,
        )

    @staticmethod
    def create_user_message(message: str) -> "ChatMessage":
        date = datetime.datetime.now()
        return ChatMessage(
            id=str(uuid.uuid4()),
            role=ChatMessageRole.User,
            content=[TextContent(content=message)],
            created_at=date,
            updated_at=date,
        )

    @staticmethod
    def create_assistant_message(message: str) -> "ChatMessage":
        date = datetime.datetime.now()
        return ChatMessage(
            id=str(uuid.uuid4()),
            role=ChatMessageRole.Assistant,
            content=[TextContent(content=message)],
            created_at=date,
            updated_at=date,
        )

    @staticmethod
    def from_dictionaries(messages: List[Dict[str, str]]) -> List["ChatMessage"]:
        """
        Converts a list of dictionaries into a list of ChatMessage objects.
        Works with simple text messages that have a role and content.
        """
        converted_messages = []
        for message in messages:
            date = datetime.datetime.now()
            converted_messages.append(
                ChatMessage(
                    id=str(uuid.uuid4()),
                    role=ChatMessageRole(message["role"]),
                    content=[TextContent(content=message["content"])],
                    created_at=date,
                    updated_at=date,
                )
            )
        return converted_messages

    def contains_tool_call(self) -> bool:
        """Returns True if the chat message contains a tool call."""
        return any(content.type == ContentType.ToolCall for content in self.content)

    def contains_tool_call_results(self) -> bool:
        """Returns True if the chat message contains tool call results."""
        return any(
            content.type == ContentType.ToolCallResult for content in self.content
        )

    def get_tool_calls(self) -> List[ToolCallContent]:
        """Returns a list of ToolCallContent objects."""
        return [
            content for content in self.content if isinstance(content, ToolCallContent)
        ]

    def get_tool_call_results(self) -> List[ToolCallResultContent]:
        """Returns a list of ToolCallResultContent objects."""
        return [
            content
            for content in self.content
            if isinstance(content, ToolCallResultContent)
        ]

    def get_as_text(self) -> str:
        """Get all content as plain text."""
        result = []
        for content in self.content:
            if isinstance(content, TextContent):
                result.append(content.content)
            elif isinstance(content, ToolCallContent):
                result.append(content.get_as_text())
            elif isinstance(content, ToolCallResultContent):
                result.append(content.get_as_text())
            elif isinstance(content, BinaryContent):
                result.append(f"Binary Content\nMime type: {content.mime_type}")
        return "\n".join(result)

    def set_custom_role(self, custom_role_name: str) -> None:
        self.role = ChatMessageRole.Custom
        self.additional_information["custom_role_name"] = custom_role_name

    def add_text(self, content: str) -> None:
        self.content.append(TextContent(content=content))

    def add_image_url(self, url: str, image_format: str) -> None:
        self.content.append(
            BinaryContent(
                storage_type=BinaryStorageType.Url,
                mime_type=f"image/{image_format}",
                content=url,
            )
        )

    def add_base64_data(self, base64_string: str, mime_type: str) -> None:
        self.content.append(
            BinaryContent(
                storage_type=BinaryStorageType.Base64,
                mime_type=mime_type,
                content=base64_string,
            )
        )
