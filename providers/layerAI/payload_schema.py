from typing import List, Optional, Literal
from pydantic import BaseModel


class AiaasAzureContentPart(BaseModel):
    type: Literal["text", "image_url"]
    text: Optional[str] = None
    image_url: Optional[str] = None
    image_url_detail: Optional[Literal["auto", "low", "high"]] = None


class AiaasAzureContent(BaseModel):
    role: Literal["system", "user", "assistant", "tool", "function"]
    name: Optional[str] = None
    content: List[AiaasAzureContentPart]


class GptGenerationParams(BaseModel):
    model: str
    messages: List[AiaasAzureContent]
    temperature: Optional[float] = None
    max_output_tokens: Optional[int] = None
    top_p: Optional[float] = None
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    timeout: Optional[float] = None
    seed: Optional[int] = None
    stream: bool = False
    response_format: Optional[Literal["text", "json_object"]] = "text"


class GptRequest(BaseModel):
    uid: Optional[str] = None
    provider: str
    use_case_id: str
    generation_params: GptGenerationParams


class EmbeddingParams(BaseModel):
    model: str
    texts: List[str]


class EmbeddingRequest(BaseModel):
    uid: Optional[str] = None
    provider: str
    use_case_id: str
    embedding_params: EmbeddingParams
