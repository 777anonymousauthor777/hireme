from typing import Dict, Union

from pydantic import Field, field_validator, computed_field
from pydantic_settings import SettingsConfigDict

from core.configuration.entities import JobPosition, RequirementTypes, Tasks, Env, Embeddings
from core.configuration.yaml import YamlSettings, YAML_PATH
from core.pipelines.utils.embeddings import get_embedding_model
from providers.layerAI.ada import ADA
from providers.layerAI.embedding_model_on_prem import EmbeddingModelOnPrem


class GlobalConfiguration(YamlSettings):
    model_config = SettingsConfigDict(yaml_file=f"{YAML_PATH}/routines/hireme.yaml", extra="forbid")  # noqa (fixed with Pydantic update)

    """
    ENV
    """
    env: Env = Field(..., alias="ENV")

    """
    THREADS
    """
    threads: int = Field(..., alias="THREADS")

    """
    EMBEDDING_MODEL_NAME
    """
    embedding_model_name: Embeddings = Field(..., alias="EMBEDDING_MODEL_NAME")

    """
    JOB_POSITION_CATALOG
    """
    job_position_catalog: Dict[JobPosition, bool] = Field(..., alias="JOB_POSITION_CATALOG")

    """
    TASKS
    """
    tasks: Tasks = Field(..., alias="TASKS")

    """
    REQUIREMENT_TYPES
    """
    requirement_types: RequirementTypes = Field(..., alias="REQUIREMENT_TYPES")

    @field_validator("tasks")
    @classmethod
    def pipeline_validation(cls, values: Tasks) -> Tasks:
        """
        It validates the pipeline config
        :param values:
        :return:
        """
        tasks = values.model_dump()

        if not len([task for task, flag in tasks.items() if flag]):
            raise ValueError("The pipeline management implies at least one task set at True!")

        return values

    @field_validator("job_position_catalog")
    @classmethod
    def validate_catalog(cls, catalog):
        if not any(catalog.values()):
            raise ValueError(f"Expected at least one True in catalog")
        return catalog

    @computed_field
    @property
    def embedding_model(self) -> Union[ADA, EmbeddingModelOnPrem]:
        model = get_embedding_model(model_name=self.embedding_model_name)
        return model
