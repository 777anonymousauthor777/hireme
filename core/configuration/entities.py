from typing import Literal

from pydantic import BaseModel, ConfigDict

Env = Literal["DEVELOPMENT", "PRODUCTION"]

JobPosition = str

LLM = Literal[
    "LLAMA",
    "GPT",
    "MIXTRAL",
    "QWEN",
    "GEMMA",
]

Embeddings = Literal[
    "ONPREM",
    "ADA",
]


class Tasks(BaseModel):
    model_config = ConfigDict(extra="forbid")
    DATASET_PREPARATION: bool
    MATCHING: bool
    STABILITY: bool
    RAG: bool
    CONSENSUS: bool


class RequirementTypes(BaseModel):
    model_config = ConfigDict(extra="forbid")
    required_competencies: bool
    required_responsibilities: bool
    required_experiences: bool
    required_education: bool
