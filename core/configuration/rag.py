import os
from typing import Any, Union

from pydantic import BaseModel, computed_field, ConfigDict, Field

from core.configuration.entities import RequirementTypes, LLM, JobPosition
from core.utils.load import get_obj_from_config_path
from providers.layerAI.ada import ADA
from providers.layerAI.gpt import GPT
from providers.layerAI.llm_on_prem import LlmOnPrem
from providers.layerAI.embedding_model_on_prem import EmbeddingModelOnPrem


class RagConfiguration(BaseModel):
    job_position: JobPosition = Field(...)
    requirement_types: RequirementTypes = Field(...)
    matching_llm_name: LLM = Field(...)
    ragas_llm_name: LLM = get_obj_from_config_path("routines/rag.yaml")["LLM"]
    ragas_embeddings: Union[ADA, EmbeddingModelOnPrem] = Field(...)
    threads: int = get_obj_from_config_path("routines/rag.yaml")["THREADS"]

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    @computed_field
    @property
    def ragas_llm(self) -> Any:
        match self.ragas_llm_name:
            case "GPT":
                llm = GPT()
            case "GEMMA":
                llm = LlmOnPrem(
                    path_config_model="llm/gemma/model.yaml", path_config_connection="llm/gemma/connection.yaml"
                )
            case "LLAMA":
                llm = LlmOnPrem(
                    path_config_model="llm/llama/model.yaml", path_config_connection="llm/llama/connection.yaml"
                )
            case _:
                raise NotImplementedError(f"RAGAS LLM {self.ragas_llm_name} not implemented yet")
        return llm

    @computed_field
    @property
    def directories(self) -> Any:
        # adding project path
        path_main = os.getenv("FOLDER")
        path_job_position = os.path.join(path_main, "TO_BE_EVALUATED", self.job_position)

        directories = dict()

        directories["MAIN"] = path_main
        directories["DESCRIPTION"] = os.path.join(path_job_position, "DESCRIPTION")
        directories["REQUIREMENTS"] = os.path.join(path_job_position, "REQUIREMENTS")
        directories["RESUME"] = os.path.join(path_job_position, "RESUME")
        directories["MATCHING"] = os.path.join(path_main, "MATCHING_1", self.job_position)
        directories["RAG"] = os.path.join(path_main, "RAG")

        return directories


def get_configuration(**kwargs):
    return RagConfiguration(**kwargs)
