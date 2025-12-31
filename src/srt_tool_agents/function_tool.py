"""
FunctionTool and ToolRegistry for creating and managing LLM tools.
Adapted from ToolAgents by Maximilian Winter.
"""

import asyncio
import typing
from abc import ABC, abstractmethod
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Tuple, Type, Union

from pydantic import BaseModel

from .utilities.pydantic_utilities import (
    add_run_method_to_dynamic_model,
    create_dynamic_model_from_function,
    create_dynamic_models_from_dictionaries,
    pydantic_model_to_openai_function_definition,
)


class BaseProcessor(ABC):
    """Abstract base class for all processors (pre and post)."""

    @abstractmethod
    def process(self, data: Any) -> Any:
        """Process the input data and return transformed data."""
        pass

    def __call__(self, data: Any) -> Any:
        return self.process(data)


class PreProcessor(BaseProcessor):
    """Abstract base class for preprocessing parameters before function execution."""

    @abstractmethod
    def process(self, parameters: dict[str, Any]) -> dict[str, Any]:
        pass


class PostProcessor(BaseProcessor):
    """Abstract base class for postprocessing function results."""

    @abstractmethod
    def process(self, result: Any) -> Any:
        pass


class ConfirmationState(Enum):
    """Represents the state of a confirmation request."""

    PENDING = auto()
    APPROVED = auto()
    REJECTED = auto()


class ConfirmationRequest:
    """Represents a confirmation request for a function execution."""

    def __init__(
        self,
        function_name: str,
        parameters: Dict[str, Any],
        description: typing.Optional[str] = None,
    ):
        self.function_name = function_name
        self.parameters = parameters
        self.description = description
        self.state = ConfirmationState.PENDING
        self._future = asyncio.Future()

    def approve(self):
        """Approve the function execution."""
        self.state = ConfirmationState.APPROVED
        self._future.set_result(True)

    def reject(self):
        """Reject the function execution."""
        self.state = ConfirmationState.REJECTED
        self._future.set_result(False)

    async def wait_for_decision(self) -> bool:
        """Wait for user decision on the confirmation request."""
        return await self._future


class FunctionTool:
    """
    Class representing a function tool for an LLM.

    Args:
        function_tool: The function tool - can be a pydantic model with a run method,
            a python function, or a tuple of an OpenAI tool specification and a callback.
        pre_processors: Preprocessors to apply before function execution.
        post_processors: Postprocessors to apply after function execution.
        debug_mode: Enable debug mode to print parameters.
        require_confirmation: Whether to require user confirmation before executing.
        confirmation_description: Optional description for the confirmation request.
        confirmation_handler: Optional callable that handles confirmation requests.
        **additional_parameters: Additional parameters to pass to the function.
    """

    def __init__(
        self,
        function_tool: Union[BaseModel, Callable, Tuple[Dict[str, Any], Callable]],
        pre_processors=None,
        post_processors=None,
        debug_mode: bool = False,
        require_confirmation: bool = False,
        confirmation_description: typing.Optional[str] = None,
        confirmation_handler: typing.Optional[
            Callable[[ConfirmationRequest], None]
        ] = None,
        **additional_parameters,
    ):
        if isinstance(function_tool, type) and issubclass(function_tool, BaseModel):
            self.model = function_tool
        elif (
            isinstance(function_tool, tuple)
            and len(function_tool) == 2
            and isinstance(function_tool[0], dict)
            and callable(function_tool[1])
        ):
            models = create_dynamic_models_from_dictionaries([function_tool[0]])
            self.model = add_run_method_to_dynamic_model(models[0], function_tool[1])
        elif callable(function_tool):
            self.model = create_dynamic_model_from_function(function_tool)
        else:
            raise ValueError("Invalid function_tool type provided")

        self.pre_processors = self._normalize_processors(pre_processors)
        self.post_processors = self._normalize_processors(post_processors)
        self.debug_mode = debug_mode
        self.additional_parameters = additional_parameters or {}
        self.require_confirmation = require_confirmation
        self.confirmation_description = confirmation_description
        self.confirmation_handler = confirmation_handler

    @staticmethod
    def _normalize_processors(
        processors: Union[
            BaseProcessor, List[BaseProcessor], Callable, List[Callable], None
        ],
    ) -> List[BaseProcessor]:
        """Normalize processors input to a list of BaseProcessor instances."""
        if processors is None:
            return []

        if not isinstance(processors, list):
            processors = [processors]

        normalized = []
        for proc in processors:
            if isinstance(proc, BaseProcessor):
                normalized.append(proc)
            elif callable(proc):
                normalized.append(
                    type(
                        "CallableProcessor",
                        (BaseProcessor,),
                        {"process": staticmethod(proc)},
                    )()
                )
            else:
                raise ValueError(f"Invalid processor type: {type(proc)}")

        return normalized

    def set_name(self, new_name: str):
        self.model.__name__ = new_name

    def set_keyword_argument(self, key: str, value: Any):
        self.additional_parameters[key] = value

    @staticmethod
    def from_pydantic_model_and_callable(
        pydantic_model: BaseModel, tool_function: Callable
    ):
        """Create a FunctionTool from a Pydantic model and a callable."""
        pydantic_model = add_run_method_to_dynamic_model(pydantic_model, tool_function)
        return FunctionTool(pydantic_model)

    @staticmethod
    def from_openai_tool(openai_tool_schema: dict, tool_function: Callable):
        """Create a FunctionTool from an OpenAI tool schema and a callable."""
        models = create_dynamic_models_from_dictionaries([openai_tool_schema])
        model = add_run_method_to_dynamic_model(models[0], tool_function)
        return FunctionTool(model)

    def to_openai_tool(self) -> dict:
        """Convert to OpenAI tool format."""
        return pydantic_model_to_openai_function_definition(self.model)

    def to_anthropic_tool(self) -> dict:
        """Convert to Anthropic tool format."""
        root = pydantic_model_to_openai_function_definition(self.model)
        function = root["function"]
        return {
            "name": function["name"],
            "description": function["description"],
            "input_schema": function["parameters"],
        }

    def enable_confirmation(self, description: typing.Optional[str] = None) -> "FunctionTool":
        """Enable confirmation for this tool."""
        self.require_confirmation = True
        if description:
            self.confirmation_description = description
        return self

    def disable_confirmation(self) -> "FunctionTool":
        """Disable confirmation for this tool."""
        self.require_confirmation = False
        return self

    def set_confirmation_handler(
        self, handler: Callable[[ConfirmationRequest], None]
    ) -> "FunctionTool":
        """Set the handler for confirmation requests."""
        self.confirmation_handler = handler
        return self

    def execute(self, parameters: Dict[str, Any]) -> Any:
        """
        Execute the function tool with the given parameters.

        Args:
            parameters: Input parameters for the function.

        Returns:
            Processed result from the function execution.
        """
        if self.require_confirmation:
            if not self.confirmation_handler:
                raise ValueError(
                    "Confirmation handler must be set when require_confirmation is True"
                )

            request = ConfirmationRequest(
                function_name=self.model.__name__,
                parameters=parameters,
                description=self.confirmation_description,
            )

            self.confirmation_handler(request)

            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    approved = asyncio.run_coroutine_threadsafe(
                        request.wait_for_decision(), loop
                    ).result()
                else:
                    approved = asyncio.run(request.wait_for_decision())
            except RuntimeError:
                approved = asyncio.run(request.wait_for_decision())

            if not approved:
                return f"Execution of {self.model.__name__} was rejected by the user."

        if self.debug_mode:
            print("Input parameters:")
            print(parameters)

        # Apply pre-processors
        processed_params = parameters
        for processor in self.pre_processors:
            try:
                processed_params = processor(processed_params)
            except Exception as e:
                print(f"Error in preprocessor: {str(e)}")
                raise

        # Execute function
        try:
            instance = self.model(**processed_params)
            result = instance.run(**self.additional_parameters)
        except Exception as e:
            print(f"Error in function execution: {str(e)}")
            return f"Error in function execution: {str(e)}"

        # Apply post-processors
        processed_result = result
        for processor in self.post_processors:
            try:
                processed_result = processor(processed_result)
            except Exception as e:
                print(f"Error in postprocessor: {str(e)}")
                raise

        return processed_result

    async def execute_async(self, parameters: Dict[str, Any]) -> Any:
        """
        Asynchronously execute the function tool with the given parameters.

        Args:
            parameters: Input parameters for the function.

        Returns:
            Processed result from the function execution.
        """
        if self.require_confirmation:
            if not self.confirmation_handler:
                raise ValueError(
                    "Confirmation handler must be set when require_confirmation is True"
                )

            request = ConfirmationRequest(
                function_name=self.model.__name__,
                parameters=parameters,
                description=self.confirmation_description,
            )

            self.confirmation_handler(request)
            approved = await request.wait_for_decision()

            if not approved:
                return f"Execution of {self.model.__name__} was rejected by the user."

        if self.debug_mode:
            print("Input parameters:")
            print(parameters)

        processed_params = parameters
        for processor in self.pre_processors:
            try:
                processed_params = processor(processed_params)
            except Exception as e:
                print(f"Error in preprocessor: {str(e)}")
                raise

        try:
            instance = self.model(**processed_params)
            result = instance.run(**self.additional_parameters)
        except Exception as e:
            print(f"Error in function execution: {str(e)}")
            return f"Error in function execution: {str(e)}"

        processed_result = result
        for processor in self.post_processors:
            try:
                processed_result = processor(processed_result)
            except Exception as e:
                print(f"Error in postprocessor: {str(e)}")
                raise

        return processed_result


class AsyncFunctionTool(FunctionTool):
    """FunctionTool variant for async function execution."""

    async def execute_async(self, parameters: Dict[str, Any]) -> Any:
        """Execute the function tool asynchronously."""
        if self.require_confirmation:
            if not self.confirmation_handler:
                raise ValueError(
                    "Confirmation handler must be set when require_confirmation is True"
                )

            request = ConfirmationRequest(
                function_name=self.model.__name__,
                parameters=parameters,
                description=self.confirmation_description,
            )

            self.confirmation_handler(request)
            approved = await request.wait_for_decision()

            if not approved:
                return f"Execution of {self.model.__name__} was rejected by the user."

        if self.debug_mode:
            print("Input parameters:")
            print(parameters)

        processed_params = parameters
        for processor in self.pre_processors:
            try:
                processed_params = processor(processed_params)
            except Exception as e:
                print(f"Error in preprocessor: {str(e)}")
                raise

        try:
            instance = self.model(**processed_params)
            result = await instance.run(**self.additional_parameters)
        except Exception as e:
            print(f"Error in function execution: {str(e)}")
            return f"Error in function execution: {str(e)}"

        processed_result = result
        for processor in self.post_processors:
            try:
                processed_result = processor(processed_result)
            except Exception as e:
                print(f"Error in postprocessor: {str(e)}")
                raise

        return processed_result


class ToolRegistry:
    """Registry for managing function tools."""

    def __init__(self):
        self.tools: Dict[str, FunctionTool] = {}

    def reset_registry(self):
        """Clear all registered tools."""
        self.tools = {}

    def add_tools(self, tools: List[FunctionTool]):
        """Add multiple tools to the registry."""
        for tool in tools:
            if tool.model.__name__ not in self.tools:
                self.tools[tool.model.__name__] = tool

    def add_tool(self, tool: FunctionTool):
        """Add a single tool to the registry."""
        if tool.model.__name__ not in self.tools:
            self.tools[tool.model.__name__] = tool

    def remove(self, tool_name: str):
        """Remove a tool from the registry."""
        del self.tools[tool_name]

    def get_tool(self, name: str) -> FunctionTool:
        """Get a tool by name."""
        return self.tools[name]

    def get_tools(self):
        """Get all registered tools."""
        return self.tools.values()

    def get_openai_tools(self) -> List[dict]:
        """Get all tools in OpenAI format."""
        return [tool.to_openai_tool() for tool in self.tools.values()]

    def get_anthropic_tools(self) -> List[dict]:
        """Get all tools in Anthropic format."""
        return [tool.to_anthropic_tool() for tool in self.tools.values()]


def cli_confirmation_handler(request: ConfirmationRequest):
    """Simple CLI-based confirmation handler."""
    print(f"\n=== Confirmation Required for Tool Use: {request.function_name} ===")
    if request.description:
        print(f"Description: {request.description}")
    print("Parameters:")
    for key, value in request.parameters.items():
        print(f"  - {key}: {value}")

    response = input("\nApprove this execution? (y/n): ").strip().lower()

    if response == "y":
        request.approve()
    else:
        request.reject()
