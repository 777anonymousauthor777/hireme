"""Utilities for the CV project."""

import json
import os
import re
from pathlib import Path
from typing import Any, get_args, get_origin, List, Dict

from pydantic import BaseModel

from core.configuration.entities import Env
from core.utils.logger import get_logger

logger = get_logger("hireme")


def extract_json_from_text(*, input_text: str) -> Any:
    """
    Extract JSON content from the input text.

    The input text should contain JSON content enclosed in triple backticks (```json ... ```).

    Args:
        input_text (str): The text containing JSON content.

    Returns:
        Any: The extracted JSON content.
    """
    # Use regex to find the JSON content within the input text
    # Since QWEN model tends to be very verbose and sometimes repeat the prompt instruction (in which we instruct with
    # the following notation) we rather to extract all occurrences and select the longest (expected to be the expected
    # answer).
    json_pattern = re.findall(r"```json(.*?)```", input_text, re.DOTALL)

    if json_pattern:
        if len(json_pattern) > 1:
            logger.warning("Response contains more than one ```json(.*?)``` element. Selected is the longest")
        json_string = str(max(json_pattern, key=len))
        json_string = json_string.replace("\t", " ")
        return json.loads(json_string)
    elif input_text.strip().startswith("{"):
        return json.loads(input_text)
    else:
        raise json.JSONDecodeError("No JSON content found in the input text.", "Not printing response", 0)


def load_data_by_id(*, file_path: Path) -> Dict[str, Any]:
    """Load the data with the specified unique id from the file path."""
    # Load the data from the JSON file
    with Path.open(file_path, encoding="utf-8") as f:
        return json.load(f)


def read_txt_file(file_path: Path) -> str:
    """Read the content of a text file."""
    with Path.open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def pydantic_model_description(model_class: BaseModel) -> Dict[str, Any]:
    """
    Generate a description of a Pydantic model, excluding any optional fields,
    and also including nested models without their optional fields.

    Args:
        model_class (BaseModel): The Pydantic model class to describe.

    Returns:
        Dict[str, Any]: A dictionary containing the field names as keys and descriptions
                        of each required Field of the model as values.
    """
    result = {}
    # Use type hints to resolve ForwardRefs and get accurate types
    type_hints = model_class.__annotations__

    for field_name, field_info in model_class.model_fields.items():
        # Skip fields that are optional (not required)
        if not field_info.is_required():
            continue

        description = field_info.description or ""
        field_type = type_hints.get(field_name, Any)
        origin = get_origin(field_type)
        args = get_args(field_type)

        if origin in (list, List):
            if args:
                elem_type = args[0]
                if isinstance(elem_type, type) and issubclass(elem_type, BaseModel):
                    # Recursively describe the nested BaseModel
                    nested_description = pydantic_model_description(elem_type)
                    if nested_description:  # Only add if there are required fields
                        result[field_name] = [nested_description]
                else:
                    # List of primitive types
                    result[field_name] = description
            else:
                # List without specified type
                result[field_name] = description
        elif isinstance(field_type, type) and issubclass(field_type, BaseModel):
            # Field is a required BaseModel
            nested_description = pydantic_model_description(field_type)
            if nested_description:  # Only add if there are required fields
                result[field_name] = nested_description
        else:
            # Primitive required field
            result[field_name] = description

    return result


def get_run_id(env: Env) -> str:
    if env == "PRODUCTION":
        folders = [c for c in os.listdir(os.getenv("FOLDER")) if c.startswith("MATCHING_")]
        if folders:
            count = max(int(c.split("_")[-1]) for c in folders) + 1
        else:
            count = 1
        run_id = f"MATCHING_{count}"
    else:
        run_id = "RUN"

    return run_id
