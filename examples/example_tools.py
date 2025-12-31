"""
Example tools demonstrating different ways to create FunctionTools.

Adapted from ToolAgents examples by Maximilian Winter.
"""

import datetime
import os
from enum import Enum
from typing import List

from pydantic import BaseModel, Field

from srt_tool_agents import FunctionTool


# =============================================================================
# Method 1: Simple function with docstring
# =============================================================================

def get_current_datetime(output_format: str) -> str:
    """
    Get the current date and time in the given format.

    Args:
        output_format: formatting string for the date and time (e.g., '%Y-%m-%d %H:%M:%S')
    """
    return datetime.datetime.now().strftime(output_format)


# =============================================================================
# Method 2: Pydantic model with run() method
# =============================================================================

class MathOperation(Enum):
    ADD = "add"
    SUBTRACT = "subtract"
    MULTIPLY = "multiply"
    DIVIDE = "divide"


class Calculator(BaseModel):
    """
    Perform a math operation on two numbers.
    """

    number_one: float = Field(..., description="First number.")
    operation: MathOperation = Field(..., description="Math operation to perform.")
    number_two: float = Field(..., description="Second number.")

    def run(self) -> float:
        if self.operation == MathOperation.ADD:
            return self.number_one + self.number_two
        elif self.operation == MathOperation.SUBTRACT:
            return self.number_one - self.number_two
        elif self.operation == MathOperation.MULTIPLY:
            return self.number_one * self.number_two
        elif self.operation == MathOperation.DIVIDE:
            return self.number_one / self.number_two
        else:
            raise ValueError("Unknown operation.")


# =============================================================================
# Method 3: OpenAI tool specification + callable
# =============================================================================

def get_current_weather(location: str, unit) -> str:
    """Get the current weather in a given location"""
    # Handle both string and enum values (enum when using from_openai_tool)
    unit_str = unit.value if hasattr(unit, 'value') else str(unit)
    unit_symbol = "°C" if "celsius" in unit_str.lower() else "°F"
    if "London" in location:
        return f"Weather in {location}: 22{unit_symbol}"
    elif "New York" in location:
        return f"Weather in {location}: 24{unit_symbol}"
    elif "North Pole" in location:
        return f"Weather in {location}: -42{unit_symbol}"
    else:
        return f"Weather in {location}: unknown"


# OpenAI-style function definition
open_ai_tool_spec = {
    "type": "function",
    "function": {
        "name": "get_current_weather",
        "description": "Get the current weather in a given location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "The city and state, e.g. San Francisco, CA",
                },
                "unit": {
                    "type": "string",
                    "description": "The unit of measurement",
                    "enum": ["celsius", "fahrenheit"],
                },
            },
            "required": ["location", "unit"],
        },
    },
}


# =============================================================================
# File operations example (more complex tools)
# =============================================================================

class ReadFileInput(BaseModel):
    """Input for reading a file."""

    filename: str = Field(..., description="The name of the file to read")


class WriteFileInput(BaseModel):
    """Input for writing to a file."""

    filename: str = Field(..., description="The name of the file to write to")
    content: str = Field(..., description="The content to write to the file")


class ListFilesInput(BaseModel):
    """Input for listing files in a directory."""

    directory: str = Field(..., description="The directory to list files from")


def read_file(input_data: ReadFileInput) -> str:
    """
    Read the contents of a file.

    Args:
        input_data: The input for the file read operation.
    """
    try:
        with open(input_data.filename, "r") as file:
            return file.read()
    except FileNotFoundError:
        return f"Error: File '{input_data.filename}' not found."
    except Exception as e:
        return f"Error reading file: {str(e)}"


def write_file(input_data: WriteFileInput) -> str:
    """
    Write content to a file.

    Args:
        input_data: The input for the file write operation.
    """
    try:
        with open(input_data.filename, "w") as file:
            file.write(input_data.content)
        return f"Successfully wrote to file '{input_data.filename}'."
    except Exception as e:
        return f"Error writing to file: {str(e)}"


def list_files(input_data: ListFilesInput) -> List[str]:
    """
    List files in a directory.

    Args:
        input_data: The input for the list files operation.
    """
    try:
        return os.listdir(input_data.directory)
    except FileNotFoundError:
        return [f"Error: Directory '{input_data.directory}' not found."]
    except Exception as e:
        return [f"Error listing files: {str(e)}"]


# =============================================================================
# Create FunctionTool instances
# =============================================================================

# From simple function
current_datetime_function_tool = FunctionTool(get_current_datetime)

# From Pydantic model
calculator_function_tool = FunctionTool(Calculator)

# From OpenAI spec
get_weather_function_tool = FunctionTool.from_openai_tool(
    open_ai_tool_spec, get_current_weather
)

# From functions with Pydantic input models
read_file_tool = FunctionTool(read_file)
write_file_tool = FunctionTool(write_file)
list_files_tool = FunctionTool(list_files)


if __name__ == "__main__":
    # Test the tools
    print("Testing tools...")

    # Test datetime tool
    result = current_datetime_function_tool.execute({"output_format": "%Y-%m-%d %H:%M:%S"})
    print(f"DateTime: {result}")

    # Test calculator tool
    result = calculator_function_tool.execute({
        "number_one": 42,
        "operation": "multiply",
        "number_two": 42
    })
    print(f"Calculator: 42 * 42 = {result}")

    # Test weather tool
    result = get_weather_function_tool.execute({
        "location": "London, UK",
        "unit": "celsius"
    })
    print(f"Weather: {result}")

    print("\nAll tools working correctly!")
