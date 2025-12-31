"""
Pydantic utilities for creating dynamic models from functions and dictionaries.
Adapted from ToolAgents by Maximilian Winter.
"""

import inspect
import re
import typing
from enum import Enum
from typing import Any, Callable, Dict, List, Type, Union

from docstring_parser import DocstringStyle, parse
from pydantic import BaseModel, Field, create_model
from pydantic_core import PydanticUndefined


def format_model_and_field_name(model_name: str) -> str:
    """Format a model name to kebab-case."""
    parts = re.findall("[A-Z][^A-Z]*", model_name)
    if not parts:
        return model_name.lower().replace("_", "-")
    return "-".join(part.lower().replace("_", "-") for part in parts)


def create_dynamic_model_from_function(
    func: Callable[..., Any],
    add_inner_thoughts: bool = False,
    inner_thoughts_field_name: str = "inner_thoughts",
):
    """
    Creates a dynamic Pydantic model from a function's type hints and docstring.

    Args:
        func: A function with type hints and docstring.
        add_inner_thoughts: Add an 'inner_thoughts' field to the model.
        inner_thoughts_field_name: Field name for inner thoughts.

    Returns:
        A dynamic Pydantic model class with the function as a 'run' method.
    """
    sig = inspect.signature(func)

    assert func.__doc__ is not None, f"Function {func.__name__} must have a docstring"
    docstring = parse(func.__doc__, style=DocstringStyle.AUTO)

    dynamic_fields = {}
    param_docs = []

    if add_inner_thoughts:
        dynamic_fields[inner_thoughts_field_name] = (str, None)

    for param in sig.parameters.values():
        if param.name == "self":
            continue

        if param.annotation == inspect.Parameter.empty:
            raise TypeError(
                f"Parameter '{param.name}' in function '{func.__name__}' lacks a type annotation"
            )

        param_doc = next(
            (d for d in docstring.params if d.arg_name == param.name), None
        )

        if not param_doc or not param_doc.description:
            raise ValueError(
                f"Parameter '{param.name}' in function '{func.__name__}' lacks a description"
            )

        param_docs.append((param.name, param_doc))

        if param.default == inspect.Parameter.empty:
            default_value = ...
        else:
            default_value = param.default

        dynamic_fields[param.name] = (
            param.annotation if param.annotation != inspect.Parameter.empty else str,
            default_value,
        )

    dynamic_model = create_model(f"{func.__name__}", **dynamic_fields)

    if add_inner_thoughts:
        dynamic_model.model_fields[inner_thoughts_field_name].description = (
            "Deep inner monologue private to you only."
        )

    for name, param_doc in param_docs:
        dynamic_model.model_fields[name].description = param_doc.description

    dynamic_model.__doc__ = (
        (docstring.short_description or "")
        + "\n"
        + (docstring.long_description or "")
    )

    def run_method_wrapper(self):
        func_args = {name: getattr(self, name) for name, _ in dynamic_fields.items()}
        return func(**func_args)

    setattr(dynamic_model, "run", run_method_wrapper)
    return dynamic_model


def add_run_method_to_dynamic_model(model: type[BaseModel], func: Callable[..., Any]):
    """
    Add a 'run' method to a Pydantic model using the provided function.

    Args:
        model: Pydantic model class.
        func: Function to be added as a 'run' method.

    Returns:
        Pydantic model class with the added 'run' method.
    """

    def run_method_wrapper(self):
        func_args = {name: getattr(self, name) for name in model.model_fields}
        return func(**func_args)

    setattr(model, "run", run_method_wrapper)
    return model


def json_schema_to_python_types(schema: str) -> type:
    """Map JSON schema types to Python types."""
    type_map = {
        "any": Any,
        "string": str,
        "number": float,
        "integer": int,
        "boolean": bool,
        "array": list,
    }
    return type_map[schema]


def list_to_enum(enum_name: str, values: List[str]) -> type:
    """Create an Enum from a list of values."""
    return Enum(enum_name, {value: value for value in values})


def convert_dictionary_to_pydantic_model(
    dictionary: dict[str, Any],
    model_name: str = "CustomModel",
    docs: dict[str, str] = None,
    docs_function: dict[str, str] = None,
) -> type[Any]:
    """
    Convert a dictionary (OpenAI tool schema) to a Pydantic model class.

    Args:
        dictionary: Dictionary representing the model structure.
        model_name: Name of the generated Pydantic model.
        docs: Documentation for fields.
        docs_function: Documentation for the function.

    Returns:
        Generated Pydantic model class.
    """
    fields: dict[str, Any] = {}
    if docs is None:
        docs = {}
    if docs_function is None:
        docs_function = {}

    if "properties" in dictionary:
        for field_name, field_data in dictionary.get("properties", {}).items():
            if field_data == "object":
                submodel = convert_dictionary_to_pydantic_model(
                    dictionary, f"{model_name}_{field_name}", docs, docs_function
                )
                fields[field_name] = (submodel, ...)
            else:
                field_type = field_data.get("type", "string")
                if field_data.get("description", None):
                    docs[field_name] = field_data["description"]
                if field_data.get("enum", []):
                    fields[field_name] = (
                        list_to_enum(field_name, field_data.get("enum", [])),
                        ...,
                    )
                elif field_type == "array":
                    items = field_data.get("items", {})
                    if items != {}:
                        array = {"properties": items}
                        array_type = convert_dictionary_to_pydantic_model(
                            array,
                            f"{model_name}_{field_name}_items",
                            docs,
                            docs_function,
                        )
                        fields[field_name] = (List[array_type], ...)
                    else:
                        fields[field_name] = (list, ...)
                elif field_type == "object":
                    submodel = convert_dictionary_to_pydantic_model(
                        field_data, f"{model_name}_{field_name}", docs, docs_function
                    )
                    fields[field_name] = (submodel, ...)
                elif field_type == "required":
                    required = field_data
                    for key, field in fields.items():
                        if key not in required:
                            fields[key] = (typing.Optional[fields[key][0]], ...)
                else:
                    field_type = json_schema_to_python_types(field_type)
                    fields[field_name] = (field_type, ...)

    if "function" in dictionary:
        for field_name, field_data in dictionary.get("function", {}).items():
            if field_name == "name":
                model_name = field_data
            elif field_name == "description":
                docs_function["__doc__"] = field_data
            elif field_name == "parameters":
                return convert_dictionary_to_pydantic_model(
                    field_data, f"{model_name}", docs, docs_function
                )

    if "parameters" in dictionary:
        field_data = {"function": dictionary}
        return convert_dictionary_to_pydantic_model(
            field_data, f"{model_name}", docs, docs_function
        )

    if "required" in dictionary:
        required = dictionary.get("required", [])
        for key, field in fields.items():
            if key not in required:
                fields[key] = (typing.Optional[fields[key][0]], ...)

    custom_model = create_model(model_name, **fields)

    if "__doc__" in docs_function:
        custom_model.__doc__ = docs_function["__doc__"]
    for field_name, doc in docs.items():
        custom_model.model_fields[field_name].description = doc

    return custom_model


def create_dynamic_models_from_dictionaries(dictionaries: list[dict[str, Any]]):
    """
    Create a list of dynamic Pydantic model classes from a list of dictionaries.

    Args:
        dictionaries: List of dictionaries representing model structures.

    Returns:
        List of generated dynamic Pydantic model classes.
    """
    dynamic_models = []
    for func in dictionaries:
        model_name = format_model_and_field_name(func.get("name", ""))
        dyn_model = convert_dictionary_to_pydantic_model(func, model_name)
        dynamic_models.append(dyn_model)
    return dynamic_models


def get_enum_type(enum: type) -> dict:
    """Determine the JSON schema type for an enum based on its members."""
    enum_values = [e.value for e in enum]
    if all(isinstance(e, int) for e in enum_values):
        return {"type": "integer", "enum": enum_values}
    elif all(isinstance(e, float) for e in enum_values):
        return {"type": "number", "enum": enum_values}
    else:
        return {"type": "string", "enum": enum_values}


def py_type_to_json_type(schema: type) -> dict:
    """Map Python types to JSON schema types."""
    type_map = {
        Any: {"type": "any"},
        str: {"type": "string"},
        float: {"type": "number"},
        int: {"type": "integer"},
        bool: {"type": "boolean"},
        list: {"type": "array"},
        dict: {"type": "object"},
    }
    return type_map[schema]


def get_openai_type(py_type: type) -> dict:
    """Map Python types to JSON schema types, handling special cases."""
    if inspect.isclass(py_type) and issubclass(py_type, Enum):
        return get_enum_type(py_type)
    elif inspect.isclass(py_type) and issubclass(py_type, BaseModel):
        return {
            "type": "object",
            "properties": pydantic_model_to_openai_function_definition(py_type)[
                "function"
            ]["parameters"]["properties"],
        }
    elif hasattr(py_type, "__origin__"):
        if py_type.__origin__ is Union:
            non_none_types = [
                get_openai_type(t) for t in py_type.__args__ if t is not type(None)
            ]
            return non_none_types
        elif py_type.__origin__ is Dict or py_type.__origin__ is dict:
            return {"type": "object"}
        elif py_type.__origin__ is List or py_type.__origin__ is list:
            return {"type": "array", "items": get_openai_type(py_type.__args__[0])}
    else:
        return py_type_to_json_type(py_type)


def pydantic_model_to_openai_function_definition(pydantic_model: Type[BaseModel]) -> dict:
    """
    Convert a Pydantic model to an OpenAI function definition.

    Args:
        pydantic_model: The Pydantic model class.

    Returns:
        OpenAI function definition dictionary.
    """
    model_schema = pydantic_model.model_json_schema()
    properties = model_schema["properties"]
    required_fields = model_schema.get("required", [])
    class_doc = inspect.getdoc(pydantic_model)
    base_class_doc = inspect.getdoc(BaseModel)
    class_description = class_doc if class_doc and class_doc != base_class_doc else ""

    function_definition = {
        "type": "function",
        "function": {
            "name": pydantic_model.__name__,
            "description": class_description,
            "parameters": {
                "type": "object",
                "properties": {},
                "required": required_fields,
            },
        },
    }

    type_hints = typing.get_type_hints(pydantic_model)
    for prop_name, prop_meta in properties.items():
        prop_type = type_hints[prop_name]
        openai_type = get_openai_type(prop_type)
        field_info = pydantic_model.model_fields.get(prop_name)
        field_description = (
            field_info.description if field_info and field_info.description else ""
        )

        if (
            isinstance(openai_type, dict)
            and field_info.default is not PydanticUndefined
            and field_info.default is not None
        ):
            continue

        if isinstance(openai_type, list) and len(openai_type) > 1:
            function_definition["function"]["parameters"]["properties"][prop_name] = {
                "type": "union",
                "options": openai_type,
            }
            if len(field_description) > 0:
                function_definition["function"]["parameters"]["properties"][prop_name][
                    "description"
                ] = field_description
        elif isinstance(openai_type, list):
            if len(field_description) > 0:
                openai_type[0]["description"] = field_description
            function_definition["function"]["parameters"]["properties"][prop_name] = (
                openai_type[0]
            )
        else:
            function_definition["function"]["parameters"]["properties"][prop_name] = {
                **openai_type
            }
            if len(field_description) > 0:
                function_definition["function"]["parameters"]["properties"][prop_name][
                    "description"
                ] = field_description

    return function_definition
