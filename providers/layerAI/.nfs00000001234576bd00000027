import logging
import os
import time
from typing import Dict, Any

import requests
import urllib3
from dotenv import dotenv_values
from requests.exceptions import HTTPError, RequestException, Timeout
from tenacity import retry, stop_after_attempt, wait_random_exponential

from core.utils.load import get_obj_from_config_path
from providers.auth_helper import get_jwt_token
from providers.layerAI.payload_schema import EmbeddingParams, EmbeddingRequest

urllib3.disable_warnings(category=urllib3.exceptions.InsecureRequestWarning)

# Number of retries for any HTTP request
N_RETRY = 5


class EmbeddingCreationError(ValueError):
    def __init__(self, message):
        self.message = message
        super().__init__(self.message)


class ADA:
    def __init__(self, path_config_connection: str = "embedding/ada/connection.yaml") -> None:
        # Load configuration
        self.config_connection = get_obj_from_config_path(path_config_connection)

        # Load LayerAI settings
        self.provider = self.config_connection["PROVIDER"]
        self.dispatcher_url = self.config_connection["DISPATCHER_URL"]
        self.embedding_creation_url = self.config_connection["EMBEDDING_PATH"]
        self.use_case_id = self.config_connection["USE_CASE_ID"]
        self.model = self.config_connection["EMBEDDING_MODEL"]
        self.verify = False

        # async
        self.init_response_url = self.config_connection["INIT_RESPONSE_PATH"]
        self.embedding_creation_url_async = self.config_connection["EMBEDDING_PATH_ASYNC"]
        self.get_response_status_url = self.config_connection["GET_RESPONSE_STATUS_PATH"]
        self.retrieve_response_url = self.config_connection["RETRIEVE_RESPONSE_PATH"]
        self.timeout = 90

        # Load environment variables from .env
        env_file = os.path.join(os.environ["DS_CONF_DIR"], ".env")
        self.app_keys = dotenv_values(env_file)
        self.client_id = self.app_keys["client_id"]
        self.client_secret = self.app_keys["client_secret"]
        self.api_gateway_endpoints: dict = {
            "test": self.app_keys["api_gateway_endpoints_test"],
            "prod": self.app_keys["api_gateway_endpoints_prod"],
        }
        self.scope = self.app_keys["scope"]

    def get_payload(self, text: str, uid: str = None) -> Dict[str, Any]:
        """
        Create a payload for the LayerAI API.

        Args:
            text (str): The text for which the embedding vector is to be generated.

        Returns:
            dict: A dictionary containing the payload for the LayerAI API.
        """

        embedding_params = EmbeddingParams(texts=[text], model=self.model)

        embedding_request = EmbeddingRequest(
            uid=uid,
            provider=self.provider,
            use_case_id=self.use_case_id,
            embedding_params=embedding_params
        )

        return embedding_request.model_dump()

    def send_request(self, payload: Dict[str, Any]) -> requests.Response:
        """
        Send a synchronous request to the LayerAI API.

        Args:
            payload (dict): The payload to send.

        Returns:
            requests.Response: The response object from requests.

        Raises:
            HTTPError: If an HTTP error occurred.
            Timeout: If a timeout occurred.
            RequestException: For other request exceptions.
        """
        token = get_jwt_token(
            client_id=self.client_id,
            client_secret=self.client_secret,
            api_gateway_endpoints=self.api_gateway_endpoints,
            scope=self.scope
        )
        response = requests.post(
            f"{self.dispatcher_url}{self.embedding_creation_url}",
            headers={"Authorization": f"Bearer {token}"},
            json=payload,
            stream=False,
            verify=self.verify,
        )
        response.raise_for_status()
        return response

    def send_async_request(self, payload: Dict[str, Any]) -> requests.Response:
        """
        Send an asynchronous request to LayerAI.

        Args:
            payload (dict): The payload to send.

        Raises:
            Exception: If there is an error during the request.
        """
        token = get_jwt_token(
            client_id=self.client_id,
            client_secret=self.client_secret,
            api_gateway_endpoints=self.api_gateway_endpoints,
            scope=self.scope
        )
        response = requests.post(
            f"{self.dispatcher_url}{self.embedding_creation_url_async}",
            headers={"Authorization": f"Bearer {token}"},
            json=payload,
            verify=self.verify,
        )
        response.raise_for_status()
        return response

    @retry(wait=wait_random_exponential(min=1, max=50), stop=stop_after_attempt(N_RETRY))
    def get_embedding(self, text: str) -> list:
        """
        Retrieve the embedding for a given text section using the OpenAI API.

        :param text: The text section for which the embedding is to be created.
        :return: The embedding vector for the given text section.
        :raises EmbeddingCreationError: If the embedding creation fails after 5 attempts.
        """
        payload = self.get_payload(text)
        try:
            response = self.send_request(payload)
            response_embeddings = response.json()["embeddings"][0]
            return response_embeddings
        except Timeout as e:
            logging.warning(f"Synchronous request timed out: {e}")
            raise TimeoutError(f"Synchronous request timed out: {e}")
        except HTTPError as e:
            logging.error(f"HTTP error during synchronous embeddings creation: {e}")
            raise
        except RequestException as e:
            logging.error(f"Request exception during synchronous embeddings creation: {e}")
            raise
        except Exception as e:
            logging.error(f"Unexpected error during synchronous embeddings creation: {e}")
            raise

    @retry(wait=wait_random_exponential(min=1, max=50), stop=stop_after_attempt(N_RETRY))
    async def get_embedding_async(self, text: str) -> list:
        """
        Retrieve the embedding for a given text section using the OpenAI API.

        :param text: The text section for which the embedding is to be created.
        :return: The embedding vector for the given text section.
        :raises EmbeddingCreationError: If the embedding creation fails after 5 attempts.
        """
        try:
            uid = self.initiate_async_request()
            payload = self.get_payload(text=text, uid=uid)
            time.sleep(0.1)
            self.send_async_request(payload)
            time.sleep(0.1)
            response_embedding = self.wait_for_response(uid)
            return response_embedding
        except Exception as e:
            logging.error(f"Error during asynchronous text generation: {e}")
            raise

    def wait_for_response(self, uid: str) -> list:
        """
        Waits for and retrieves the response from LayerAI API for the given UID.

        Args:
            uid (str): The UID of the asynchronous request.

        Returns:
            str: The response text.

        Raises:
            Exception: If there is an error during the request or timeout.
        """
        token = get_jwt_token(
            client_id=self.client_id,
            client_secret=self.client_secret,
            api_gateway_endpoints=self.api_gateway_endpoints,
            scope=self.scope
        )
        status_ready = False
        count = 0
        max_attempts = self.timeout
        sleep_interval = 1  # in seconds

        while not status_ready and count < max_attempts:
            count += 1
            try:
                status_response = requests.get(
                    f"{self.dispatcher_url}{self.get_response_status_url}/{uid}",
                    headers={"Authorization": f"Bearer {token}"},
                    verify=self.verify,
                )
                status_response.raise_for_status()
                status_json = status_response.json()
                last_status = status_json.get("status")
                status_ready = last_status == 15 and status_response.status_code == 200

                if status_ready:
                    break
                else:
                    time.sleep(sleep_interval)
            except Exception as e:
                logging.error(f"Error checking status of asynchronous request: {e}")
                raise

        if not status_ready:
            raise TimeoutError(f"Async request with UID {uid} did not complete within the expected time.")

        try:
            response = requests.get(
                f"{self.dispatcher_url}{self.retrieve_response_url}/{self.use_case_id}/{uid}",
                headers={"Authorization": f"Bearer {token}"},
                verify=self.verify,
            )
            response.raise_for_status()
            response_embeddings = response.json()["embeddings"][0]
            return response_embeddings
        except Exception as e:
            logging.error(f"Error retrieving asynchronous response: {e}")
            raise

    def initiate_async_request(self) -> str:
        """
        Initiate an asynchronous request by getting a UID.

        Returns:
            str: The UID for the asynchronous request.

        Raises:
            Exception: If there is an error during the request.
        """
        token = get_jwt_token(
            client_id=self.client_id,
            client_secret=self.client_secret,
            api_gateway_endpoints=self.api_gateway_endpoints,
            scope=self.scope
        )
        try:
            init_response = requests.post(
                f"{self.dispatcher_url}{self.init_response_url}/",
                headers={"Authorization": f"Bearer {token}"},
                json={"use_case_id": self.use_case_id},
                verify=self.verify,
            )
            init_response.raise_for_status()
            uid = init_response.json()["id"].split("/")[-1]
            return uid
        except Exception as e:
            logging.error(f"Error initiating asynchronous request: {e}")
            raise
