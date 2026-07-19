from typing import List, Optional
from pydantic import BaseModel


class LLMInterfaceMessage(BaseModel):
    role: str
    content: str


class LLMInterfaceParams(BaseModel):
    model: str
    messages: List[LLMInterfaceMessage]
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    stream: bool = False
