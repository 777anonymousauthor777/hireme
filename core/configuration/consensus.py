import json
import os
from pathlib import Path
from typing import Any, Union

from pydantic import BaseModel, computed_field, ConfigDict, Field

from core.configuration.entities import RequirementTypes, JobPosition
from providers.layerAI.ada import ADA
from providers.layerAI.embedding_model_on_prem import EmbeddingModelOnPrem


class ConsensusConfiguration(BaseModel):
    job_position: JobPosition = Field(...)
    requirement_types: RequirementTypes = Field(...)
    threads: int = Field(...)
    embedding_model: Union[ADA, EmbeddingModelOnPrem] = Field(...)

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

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
        directories["CONSENSUS"] = os.path.join(path_main, "CONSENSUS")

        return directories

    @computed_field
    @property
    def requirements(self) -> dict:
        with open(Path(self.directories["REQUIREMENTS"], f"{self.job_position}.json"), "r") as file:
            requirements = json.load(file)["requirements"]

        requirements = {k: v for k, v in requirements.items() if self.requirement_types.model_dump()[k]}

        return requirements


def get_configuration(**kwargs):
    return ConsensusConfiguration(**kwargs)
