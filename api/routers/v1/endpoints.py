import logging

from fastapi import Query
from fastapi.responses import JSONResponse
from fastapi.routing import APIRouter

from core.configuration.entities import Tasks, Embeddings
from core.routines.gold_standard_benchmarking import gold_standard_benchmarking
from core.routines.gold_standard_generation import gold_standard_generation
from core.routines.hireme import hireme_main
from core.configuration.global_config import GlobalConfiguration
from core.utils.logger import get_logger

logger = get_logger("hireme")

# increasing logging level of httpx and _client to avoid annoying messages
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("_client").setLevel(logging.WARNING)

router = APIRouter(default_response_class=JSONResponse)


@router.get(
    "/run_all_tasks",
    summary="Run all steps of the engine",
    tags=["HIREME"],
)
def run_all_tasks():
    config_global = GlobalConfiguration()
    # forcing tasks to be all true
    tasks = Tasks(**{k: True for k in config_global.tasks.model_fields_set})
    hireme_main(tasks=tasks)

    return {"message": f"HIREME started run_all"}


@router.get(
    "/run_selected_tasks",
    summary="Run steps selected in config/routines/hireme.yaml",
    tags=["HIREME"],
)
def run_selected_tasks():
    config_global = GlobalConfiguration()
    hireme_main(tasks=config_global.tasks)

    return {"message": f"HIREME started run_tasks"}


@router.get(
    "/gold_standard_generation",
    summary="Generate template for gold-standard evaluation",
    tags=["HIREME"],
)
def api_gold_standard_generation():
    gold_standard_generation()

    return {"message": f"HIREME started gold_standard_generation"}


@router.get(
    "/gold_standard_benchmarking",
    summary="Comparing HIREME with gold standard evaluations",
    tags=["HIREME"],
)
def api_gold_standard_benchmarking(embedding_model_name: Embeddings = Query("ADA")):
    gold_standard_benchmarking(embedding_model_name=embedding_model_name)

    return {"message": f"HIREME started gold_standard_benchmarking"}
