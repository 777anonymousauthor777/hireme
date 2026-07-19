import os
from typing import Any

from pydantic import BaseModel, computed_field, ConfigDict, Field

from core.configuration.entities import RequirementTypes, LLM, JobPosition
from providers.layerAI.gpt import GPT
from providers.layerAI.llm_on_prem import LlmOnPrem


class MatchingConfiguration(BaseModel):
    run_id: str = Field(...)
    job_position: JobPosition = Field(...)
    requirement_types: RequirementTypes = Field(...)

    llm_name: LLM = Field(...)

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    @computed_field
    @property
    def llm(self) -> Any:
        match self.llm_name:
            case "GPT":
                llm = GPT()
            case "LLAMA":
                llm = LlmOnPrem(
                    path_config_model="llm/llama/model.yaml", path_config_connection="llm/llama/connection.yaml"
                )
            case "MIXTRAL":
                llm = LlmOnPrem(
                    path_config_model="llm/mixtral/model.yaml", path_config_connection="llm/mixtral/connection.yaml"
                )
            case "QWEN":
                llm = LlmOnPrem(
                    path_config_model="llm/qwen/model.yaml",
                    path_config_connection="llm/qwen/connection.yaml",
                )
            case "GEMMA":
                llm = LlmOnPrem(
                    path_config_model="llm/gemma/model.yaml", path_config_connection="llm/gemma/connection.yaml"
                )
            case _:
                raise NotImplementedError(f"LLM {self.llm_name} not implemented yet")
        return llm

    @computed_field
    @property
    def directories(self) -> Any:
        # adding project path
        path_main = os.path.join(os.getenv("FOLDER"))
        path_job_position = os.path.join(path_main, "TO_BE_EVALUATED", self.job_position)

        directories = {
            "MAIN": path_main,
            "DESCRIPTION": os.path.join(path_job_position, "DESCRIPTION"),
            "REQUIREMENTS": os.path.join(path_job_position, "REQUIREMENTS"),
            "RESUME": os.path.join(path_job_position, "RESUME"),
            "MATCHING": os.path.join(path_main, self.run_id, self.job_position),
        }

        return directories


def get_configuration(**kwargs):
    return MatchingConfiguration(**kwargs)
