import os
from typing import Dict

from core.utils.load import get_obj_from_config_path


def retrieve_prompt(task: str, llm_name: str) -> Dict[str, str]:
    task = task.lower()
    folder_prompt: str = os.path.join(os.getenv("APP_CONF_DIR"), "prompts")

    if task not in os.listdir(folder_prompt):
        raise ImportError(f"Prompt folder for task '{task}' not created in {folder_prompt}")

    folder_prompt_task: str = os.path.join(folder_prompt, task)

    # Setting as base prompt the one in "base.yaml".
    # In case of specific prompt for the task and llm considered, it is replaced.
    prompt_path = os.path.join(folder_prompt_task, "base.yaml")
    for file in os.listdir(folder_prompt_task):
        if llm_name.lower() in file.lower():
            prompt_path = os.path.join(folder_prompt_task, f"{llm_name.lower()}.yaml")

    prompt: dict = get_obj_from_config_path(prompt_path)

    return prompt
