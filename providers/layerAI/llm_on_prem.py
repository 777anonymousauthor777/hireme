import asyncio
import time
from typing import List, Dict, Any

from openai import OpenAI, AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

from core.utils.load import get_obj_from_config_path
from core.utils.logger import get_logger
from providers.layerAI.payload_llm_interface import LLMInterfaceParams, LLMInterfaceMessage
from providers.layerAI.payload_schema import AiaasAzureContent

logger = get_logger("hireme")


# Number of retries for any HTTP request
N_RETRY = 5


class LlmOnPrem:
    """Abstract GPT class to handle text generation using LayerAI API."""

    def __init__(self, path_config_model: str, path_config_connection: str):
        """
        Initialize the GPT class by loading configurations.

        Args:
            path_config_model (str): Path to the model configuration file.
            path_config_connection (str): Path to the LayerAI configuration file.
        """
        # Load configuration
        self.config_model = get_obj_from_config_path(path_config_model)
        self.config_connection = get_obj_from_config_path(path_config_connection)

        # Load LayerAI settings
        self.dispatcher_url = self.config_connection["DISPATCHER_URL"]
        self.model = self.config_connection["MODEL"]
        self.verify = False

        # Load model parameters
        self.temperature = self.config_model["TEMPERATURE"]
        self.top_p = self.config_model["TOP_P"]
        self.stream = self.config_model["STREAM"]
        self.frequency_penalty = self.config_model["FREQUENCY_PENALTY"]
        self.presence_penalty = self.config_model["PRESENCE_PENALTY"]
        self.max_tokens = self.config_model["MAX_TOKENS"]

    @staticmethod
    def get_stream_output(s):
        output = ""
        for n in s:
            if len(n.choices) == 0 or n.choices[0].delta.content is None:
                continue
            output += n.choices[0].delta.content
        return output

    @staticmethod
    async def get_stream_output_async(s):
        output = ""
        async for n in s:
            if len(n.choices) == 0 or n.choices[0].delta.content is None:
                continue
            output += n.choices[0].delta.content
        return output

    @retry(wait=wait_random_exponential(min=1, max=50), stop=stop_after_attempt(N_RETRY))
    def generate_text(self, messages: List[AiaasAzureContent]) -> str:
        """
        Generate text using GPT asynchronously.

        Args:
            messages (list): A list of conversation messages.

        Returns:
            str: The generated text from the asynchronous request.

        Raises:
            Exception: If there is an error during the request.
        """
        try:
            client = OpenAI(base_url=self.dispatcher_url, api_key=self.config_connection["API_KEY"])

            payload = self.get_payload(messages=messages)
            time.sleep(1)
            stream = client.chat.completions.create(**payload)
            time.sleep(1)
            response_text = self.get_stream_output(stream)
            return response_text
        except Exception as e:
            logger.error(f"Error during asynchronous text generation: {e}")
            raise

    # @retry(wait=wait_random_exponential(min=1, max=50), stop=stop_after_attempt(N_RETRY))
    async def generate_text_async(self, messages: List[AiaasAzureContent]) -> str:
        """
        Generate text using GPT asynchronously.

        Args:
            messages (list): A list of conversation messages.

        Returns:
            str: The generated text from the asynchronous request.

        Raises:
            Exception: If there is an error during the request.
        """
        try:
            payload = self.get_payload(messages=messages)
            await asyncio.sleep(0.4)
            async with AsyncOpenAI(
                base_url=self.dispatcher_url, api_key=self.config_connection["API_KEY"], timeout=300
            ) as client:
                stream = await client.chat.completions.create(**payload)
                # useless to wait for collecting answers.
                # await asyncio.sleep(0.4)
                response_text = await self.get_stream_output_async(stream)
            return response_text
        except Exception as e:
            logger.error(f"Error during asynchronous text generation: {e}")
            raise

    def get_payload(self, messages: List[AiaasAzureContent]) -> Dict[str, Any]:
        """
        Create a payload for the LayerAI API.

        Args:
            messages (list): A list of messages in the conversation.

        Returns:
            dict: A dictionary containing the payload for the LayerAI API.
        """

        # fixing content as expected by LlmOnPrem (only "role" and "content")
        messages = [LLMInterfaceMessage(role=message.role, content=message.content[0].text) for message in messages]

        payload_model = LLMInterfaceParams(
            messages=messages,
            model=self.model,
            stream=self.stream,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p,
            frequency_penalty=self.frequency_penalty,
            presence_penalty=self.presence_penalty,
            verfiy=self.verify,
        )

        return payload_model.model_dump()
