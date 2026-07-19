from base64 import b64encode

import requests

from core.utils.logger import get_logger

logger = get_logger("hireme")


def get_jwt_token(
    client_id: str,
    client_secret: str,
    api_gateway_endpoints: dict,
    scope: str,
    env: str = "prod",
) -> str:
    """
    Retrieve the jwt token from the api gateway.

    For the provided client_id, client_secret and environment.
    """

    basic = encode_auth_header(client_id, client_secret)
    headers = {
        "content-type": "application/x-www-form-urlencoded",
        "Authorization": f"Basic {basic}",
    }
    try:
        response = requests.post(
            f"{api_gateway_endpoints[env]}/auth/oauth/v2/token",
            headers=headers,
            data={"grant_type": "gen_jwt", "scope": scope},
            verify=False,  # keep this for testing from local env
        )
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        logger.error(f"An error occurred while retrieving the JWT Token: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error occurred while retrieving the JWT Token: {e}")
        raise
    return response.json()["access_token"]


def encode_auth_header(client_id: str, client_secret: str) -> str:
    """
    Encode the client_id and client_secret as a base64 string.

    For the Authorization header of the LayerAI call.
    """
    return b64encode(f"{client_id}:{client_secret}".encode()).decode("utf-8")
