import asyncio
import time
from typing import List, Dict, Any

from openai import OpenAI, AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

from core.utils.load import get_obj_from_config_path
from core.utils.logger import get_logger
from providers.layerAI.payload_embedding_model_on_prem import EmbeddingModelOnPremGenerationParams

logger = get_logger("hireme")


# Number of retries for any HTTP request
N_RETRY = 10


class EmbeddingModelOnPrem:
    """Abstract GPT class to handle text generation using LayerAI API."""

    def __init__(self, path_config_connection: str = "embedding/qwen/connection.yaml"):
        """
        Initialize the GPT class by loading configurations.

        Args:
            path_config_connection (str): Path to the LayerAI configuration file.
        """
        # Load configuration
        self.config_connection = get_obj_from_config_path(path_config_connection)

        # Load LayerAI settings
        self.dispatcher_url = self.config_connection["DISPATCHER_URL"]
        self.model = self.config_connection["MODEL"]
        self.verify = False

    def get_payload(self, text: str) -> Dict[str, Any]:
        """
        Create a payload for the LayerAI API.

        Args:
            text (str): The text for which the embedding vector is to be generated.

        Returns:
            dict: A dictionary containing the payload for the LayerAI API.
        """

        generation_params = EmbeddingModelOnPremGenerationParams(
            input=[text.replace("\n", " ")],
            model=self.model,
            verfiy=self.verify,
        )

        return generation_params.model_dump()

    @retry(wait=wait_random_exponential(min=1, max=50), stop=stop_after_attempt(N_RETRY))
    def get_embedding(self, text: str) -> List:
        """
        Generate embedding using qwen2-1.5B.

        Args:
            text (str): The text for which the embedding vector is to be generated.

        Returns:
            str: The embedding vector for the given text section.

        Raises:
            Exception: If there is an error during the request.
        """
        try:
            client = OpenAI(base_url=self.dispatcher_url, api_key=self.config_connection["API_KEY"])

            payload = self.get_payload(text=text)
            time.sleep(1)
            response = client.embeddings.create(**payload)
            time.sleep(1)
            response_vector = response.data[0].embedding
            return response_vector
        except Exception as e:
            logger.error(f"Error during embedding generation: {e}")
            raise

    @retry(wait=wait_random_exponential(min=1, max=50), stop=stop_after_attempt(N_RETRY))
    async def get_embedding_async(self, text: str) -> List:
        """
        Generate embedding using qwen2-1.5B asynchronously.

        Args:
            text (str): The text for which the embedding vector is to be generated.

        Returns:
            str: The embedding vector for the given text section.

        Raises:
            Exception: If there is an error during the request.
        """
        try:
            client = AsyncOpenAI(base_url=self.dispatcher_url, api_key=self.config_connection["API_KEY"])

            payload = self.get_payload(text=text)
            await asyncio.sleep(0.5)
            response = await client.embeddings.create(**payload)
            await asyncio.sleep(0.5)
            response_vector = response.data[0].embedding
            return response_vector
        except Exception as e:
            logger.error(f"Error during asynchronous embedding generation: {e}")
            raise
