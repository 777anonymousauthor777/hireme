from typing import List
from pydantic import BaseModel


class EmbeddingModelOnPremGenerationParams(BaseModel):
    model: str
    input: List[str]
