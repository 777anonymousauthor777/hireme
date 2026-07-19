"""Module to match a job position with a user profile."""

import json
from typing import List, Dict, Any, Union, Type

from pydantic import ValidationError
from tenacity import retry, stop_after_attempt, wait_random_exponential, RetryError

from core.pipelines.matching.schema import (
    RequiredResponsibility,
    RequiredCompetence,
    RequiredExperience,
    RequiredEducation,
    MismatchError,
)
from core.pipelines.matching.schema import override_evaluation
from core.pipelines.dataset_preparation.schema import Matching
from core.pipelines.utils.prompt import retrieve_prompt
from core.pipelines.utils.regex import convert_single_to_double_quotes
from core.routines.utils import extract_json_from_text
from core.utils.load import get_obj_from_config_path
from core.utils.logger import get_logger
from providers.layerAI.gpt import GPT
from providers.layerAI.llm_on_prem import LlmOnPrem
from providers.layerAI.payload_schema import AiaasAzureContent, AiaasAzureContentPart

MATCHING_RETRY = 10


logger = get_logger("hireme")


def log_after(retry_state):
    logger.warning(f"User-Job Matching attempt {retry_state.attempt_number}/{MATCHING_RETRY} failed.")


class UserJobMatchingError(Exception):
    """Exception raised for errors in User-Job Matching process."""

    pass


class Explanation:
    """Class to match a job position with a user profile."""

    def __init__(
        self,
        llm_name: str,
        llm_model: Union[GPT, LlmOnPrem],
        task: str,
        response_schema: Type[
            Union[RequiredCompetence, RequiredResponsibility, RequiredExperience, RequiredEducation, Matching]
        ],
    ):
        """
        Initialize the MatchingJobCV.

        Args:
            llm_model: LLM model to use
            task: what to do.
        """
        self.llm_name = llm_name
        self.llm_model = llm_model
        self.response_schema = response_schema

        self.system_prompt = None
        self.explanation_prompt = None
        self.evaluation_json_model = None

        self.select_prompt(task=task, llm_name=llm_name)

        return

    def select_prompt(self, task: str, llm_name: str):
        """
        Selects and loads the appropriate prompt configuration for a given task and LLM.

        This method retrieves the prompt configuration file (YAML format) based on the specified
        task and LLM name. It searches within a predefined directory structure under the
        APP_CONF_DIR/prompts folder. If a task-specific folder does not exist, it raises an error.
        The method uses a base prompt file ("base.yaml") by default, but replaces it with a
        LLM-specific file (e.g., "mixtral.yaml") if available in the task folder.

        Parameters:
            task (str): The name of the task for which the prompt is needed.
            llm_name (str): The name of the LLM (e.g., "mixtral", "llama") for which the prompt is tailored.

        Raises:
            ImportError: If the prompt folder for the specified task does not exist.

        Sets:
            self.system_prompt (str): The system prompt string to be used.
            self.explanation_prompt (str): The explanation prompt string to be used.

        Returns:
            None
        """
        prompt = retrieve_prompt(task=task, llm_name=llm_name)
        self.system_prompt = prompt["prompt_system"]
        self.explanation_prompt = prompt["prompt_explanation"]

        return

    def build_messages(
        self, prompt_details: Dict[str, Union[str, dict]], system_prompt: str = None, explanation_prompt: str = None
    ) -> List[AiaasAzureContent]:
        """
        Build the messages payload for the GPT request.
        Returns:
            list: List of messages to be sent to GPT.
        """

        if not system_prompt:
            system_prompt = self.system_prompt
        if not explanation_prompt:
            explanation_prompt = self.explanation_prompt

        messages: List[AiaasAzureContent] = []

        messages.append(
            # Add system prompt
            AiaasAzureContent(
                role="system",
                content=[AiaasAzureContentPart(type="text", text=system_prompt)],
            )
        )

        text = explanation_prompt.format(**prompt_details)
        messages.append(
            AiaasAzureContent(
                role="user",
                content=[
                    AiaasAzureContentPart(
                        type="text",
                        text=text,
                    ),
                ],
            )
        )
        return messages

    def formatting_answer(self, input_text: str) -> dict:
        try:
            response: dict = extract_json_from_text(input_text=input_text)
        except json.JSONDecodeError as e:
            # Try fixing the JSON only for specific error
            if "Expecting property name enclosed in double quotes" in str(e):
                fixed_text = convert_single_to_double_quotes(text=input_text)
                # try to parse, calling itself
                response: dict = self.formatting_answer(input_text=fixed_text)
            else:
                raise json.JSONDecodeError(f"LLM response: {e}. Response text: {input_text}", "ciao", 0)
        except ValidationError as e:
            raise ValueError(f"Unexpected JSON structure provided by LLM: {e}. Response text: {input_text}")
        except Exception as e:
            raise ValueError(f"Error converting LLM response: {e}. Response text: {input_text}")
        return response

    async def formatting_answer_with_llm(self, input_text: str) -> str:
        prompt = get_obj_from_config_path("prompts/matching/formatting.yaml")
        messages = self.build_messages(
            system_prompt=prompt["prompt_system"],
            explanation_prompt=prompt["prompt_explanation"],
            prompt_details={"input_text": input_text},
        )
        response: str = await self.llm_model.generate_text_async(messages)
        return response

    def _response_validation(self, response: dict) -> dict:
        """
        In order to ensure a correct format, only chosen field are to be included.
        Extra fields are drop. Missing fields are filled with default values. Fields which are part of requirement are
        replaced by requirement itself (sometimes LLM return slightly different names, so we keep the original).
        """

        # assessing schema
        try:
            response = self.response_schema(**response).model_dump()
            return response
        except ValidationError as e:
            # If there are extra fields, remove them and retry
            errors = e.errors()
            extra_keys = [err["loc"][0] for err in errors if err["type"] == "value_error.extra"]
            if extra_keys:
                # Remove extra keys
                for key in extra_keys:
                    response.pop(key, None)
                # Retry validation recursively
                return self._response_validation(response=response)
            else:
                raise ValueError(e)
        except MismatchError:
            response = override_evaluation(response=response)
            return self._response_validation(response=response)
        except Exception as e:
            raise NotImplementedError(f"Response does not respect the requested schema - {e}")

    @retry(
        wait=wait_random_exponential(min=1, max=50),
        stop=stop_after_attempt(MATCHING_RETRY),
        # before=log_before,
        after=log_after,
    )
    async def __get_explanation(self, prompt_details: Dict[str, Any]) -> Dict[str, Any]:
        """ """

        messages = self.build_messages(prompt_details=prompt_details)

        # Interrogating the LLM
        try:
            response_text = await self.llm_model.generate_text_async(messages)
        except RetryError as e:
            raise ConnectionError(f"Asynchronous request failed despite {MATCHING_RETRY} attempts. Error: {e}")
        except Exception as e:
            raise ConnectionError(f"Error during asynchronous request for User-Job Matching: {e}")

        # Converting the answer from string to dict
        try:
            response: dict = self.formatting_answer(input_text=response_text)
        except json.JSONDecodeError:
            response_text_reviewed: str = await self.formatting_answer_with_llm(input_text=response_text)
            try:
                response: dict = self.formatting_answer(input_text=response_text_reviewed)
            except Exception as e:
                raise ValueError(f"Propagating - {e}")
        except Exception as e:
            raise ValueError(f"Propagating - {e}")

        # Update dictionary for Matching task, where we manually append the name of the requirement
        # (see pipelines/matching/matching.py)
        try:
            if "requirement" in prompt_details:
                response.update(prompt_details["requirement"])
            response = self._response_validation(response=response)
        except Exception as e:
            raise ValueError(f"Propagating - {e}")

        return response

    async def get_explanation(self, prompt_details: Dict[str, Any]):
        """
        Fill me with description
        """
        try:
            evaluation = await self.__get_explanation(prompt_details=prompt_details)
            return evaluation

        except RetryError as e:
            msg = (
                f"User-Job Matching failed despite {MATCHING_RETRY} retries. "
                f"Error: {e}\nLast exception: {e.last_attempt.exception()}"
            )
            raise UserJobMatchingError(msg) from e

        except json.JSONDecodeError as e:
            msg = f"Error extracting JSON from LLM response while performing User-Job Matching: {e}"
            raise UserJobMatchingError(msg) from e

        except ValidationError as e:
            msg = (
                f"Error validating LLM response. "
                f"Unexpected JSON structure provided while performing User-Job Matching: {e}."
            )
            raise UserJobMatchingError(msg) from e

        except Exception as e:
            msg = f"Error during User-Job Matching: {e}"
            raise UserJobMatchingError(msg) from e
