import os
from typing import Any

from pydantic import BaseModel, computed_field, ConfigDict, Field

# from core.configuration.directories import MainDirectoriesConfiguration
from core.configuration.entities import LLM, JobPosition
from providers.layerAI.gpt import GPT
from providers.layerAI.llm_on_prem import LlmOnPrem


class RequirementsConfiguration(BaseModel):
    job_position: JobPosition = Field(...)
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
        path_main = os.getenv("FOLDER")
        path_jp = os.path.join(path_main, "TO_BE_EVALUATED", self.job_position)

        directories = dict()
        directories["MAIN"] = path_main
        directories["DESCRIPTION"] = os.path.join(path_jp, "DESCRIPTION")
        directories["REQUIREMENTS"] = os.path.join(path_jp, "REQUIREMENTS")
        directories["RESUME"] = os.path.join(path_jp, "RESUME")

        return directories


def get_configuration(**kwargs):
    return RequirementsConfiguration(**kwargs)
