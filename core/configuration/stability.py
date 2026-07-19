import os
from typing import Any, Union

from pydantic import BaseModel, computed_field, ConfigDict, Field, model_validator

from core.configuration.entities import RequirementTypes, LLM, JobPosition
from core.utils.load import get_obj_from_config_path
from providers.layerAI.ada import ADA
from providers.layerAI.embedding_model_on_prem import EmbeddingModelOnPrem


class StabilityConfiguration(BaseModel):
    job_position: JobPosition = Field(...)
    requirement_types: RequirementTypes = Field(...)
    llm_name: LLM = Field(...)
    count_experiments: int = get_obj_from_config_path("routines/matching.yaml")["EXPERIMENTS"]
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
        directories["STABILITY"] = os.path.join(path_main, "STABILITY")

        directories["MATCHING"] = []
        for i in range(1, self.count_experiments + 1):
            directories["MATCHING"].append(os.path.join(path_main, f"MATCHING_{i}", self.job_position))

        return directories

    @model_validator(mode="after")
    def checking_directories(self):
        """
        Checking if all the experiments run are aligned in terms of folders created.
        Resumes and scores are checked in the dedicated method checking_folders_job_position.
        """

        if len([c for c in os.listdir(os.getenv("FOLDER")) if "MATCHING_" in c]) != self.count_experiments:
            raise ReferenceError(f"Number of folders 'MATCHING' is not {self.count_experiments} as expected")

        for directory in self.directories["MATCHING"]:
            if not os.path.isdir(directory):
                raise NotADirectoryError(f"Expected {self.count_experiments} experiments for {self.job_position}")

        return self


def get_configuration(**kwargs):
    return StabilityConfiguration(**kwargs)
