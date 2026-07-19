from typing import List, Union

from langchain_core.outputs.generation import Generation
from langchain_core.outputs.llm_result import LLMResult
from ragas.embeddings.base import BaseRagasEmbeddings
from ragas.llms.base import BaseRagasLLM

from core.utils.load import get_obj_from_config_path
from providers.layerAI.ada import ADA
from providers.layerAI.embedding_model_on_prem import EmbeddingModelOnPrem
from providers.layerAI.gpt import GPT
from providers.layerAI.llm_on_prem import LlmOnPrem
from providers.layerAI.payload_schema import AiaasAzureContent, AiaasAzureContentPart


class CustomRagasLLM(BaseRagasLLM):
    def __init__(self, model: Union[GPT, LlmOnPrem]):
        self.model = model

    def is_finished(self, response: LLMResult) -> bool:
        return True

    @staticmethod
    def _fix_prompt_decomposition(prompt):
        """
        Fixing decomposition prompt, in particular for Factual Correctness metric (RAGAS metric).
        The motivation lies in GPT's behaviour which used to re-elaborate short
        sentences such as "Office 365" ----> "Office 365 is a suite for many tasks" which is out of scope.
        """
        text_to_replace = get_obj_from_config_path("prompts/rag/decomposition.yaml")["PROMPT"]
        prompt.text = prompt.text.replace("Now perform the same with the following input", text_to_replace)
        return prompt

    def generate_text(self, prompt, n=1, temperature: float = 1e-8, stop=None, callbacks=None):
        decomposition = "Decompose and break down each of the input sentences into one or more standalone statements."
        if decomposition in prompt.to_string():
            prompt = self._fix_prompt_decomposition(prompt=prompt)

        res = self.model.generate_text(
            messages=[
                AiaasAzureContent(
                    role="user",
                    content=[
                        AiaasAzureContentPart(
                            type="text",
                            text=prompt.to_string(),
                        ),
                    ],
                )
            ]
        )

        llm_result = LLMResult(generations=[[Generation(text=res)]])

        return llm_result

    async def agenerate_text(self, prompt, n=1, temperature: float = 1e-8, stop=None, callbacks=None):
        decomposition = "Decompose and break down each of the input sentences into one or more standalone statements."
        if decomposition in prompt.to_string():
            prompt = self._fix_prompt_decomposition(prompt=prompt)

        res = []
        for _ in range(n):
            tmp = await self.model.generate_text_async(
                messages=[
                    AiaasAzureContent(
                        role="user",
                        content=[
                            AiaasAzureContentPart(
                                type="text",
                                text=prompt.to_string(),
                            ),
                        ],
                    )
                ]
            )
            res.append(Generation(text=tmp))

        # llm_result = LLMResult(generations=[[Generation(text=res)]])
        llm_result = LLMResult(generations=[res])

        return llm_result


# TODO: implement switch between EmbeddingModelOnPrem and LayerAI
class CustomRagasEmbeddings(BaseRagasEmbeddings):
    def __init__(self, embedding_model: Union[ADA, EmbeddingModelOnPrem]):
        super().__init__()
        self.embedding_model = embedding_model

    def embed_query(self, text: str) -> List[float]:
        """Embed query text.
        Args:
            text: Text to embed.
        Returns:
            Embedding.
        """
        return self.embedding_model.get_embedding(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed search docs.

        Args:
            texts: List of text to embed.

        Returns:
            List of embeddings.
        """
        return [self.embedding_model.get_embedding(text) for text in texts]

    async def aembed_query(self, text: str) -> List[float]:  # FIXME: to be tested! @Stella
        """Embed query text.
        Args:
            text: Text to embed.
        Returns:
            Embedding.
        """
        return await self.embedding_model.get_embedding_async(text)

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:  # FIXME: to be tested! @Stella
        """Embed search docs.

        Args:
            texts: List of text to embed.

        Returns:
            List of embeddings.
        """
        return [await self.embedding_model.get_embedding_async(text) for text in texts]
