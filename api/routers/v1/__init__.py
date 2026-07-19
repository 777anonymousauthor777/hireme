from fastapi.routing import APIRouter

from core.utils.load import get_obj_from_config_path
from . import endpoints

app_configs = get_obj_from_config_path("app.yaml")


def _build_router() -> APIRouter:
    rt = APIRouter(
        # tags=[app_configs["application"]["name"]]
    )
    rt.include_router(endpoints.router, prefix="")

    return rt


router = _build_router()
