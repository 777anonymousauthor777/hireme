import os
import time

import pandas as pd

from core.configuration.global_config import GlobalConfiguration
from core.configuration.rag import get_configuration, RagConfiguration
from core.pipelines.rag.rag import calculate_metrics
from core.utils.aggregate import aggregate_metrics, table_rag_preparation
from core.utils.directories import create_directories
from core.utils.load import get_obj_from_config_path
from core.utils.logger import get_logger
from core.utils.timing import timing

logger = get_logger("hireme")


@timing
def rag_metrics():
    """
    Compute stability
    """

    config_global = GlobalConfiguration()

    directory = os.path.join(os.getenv("FOLDER"), "RAG")
    create_directories(directories=directory, prune=True)

    job_positions = [k for k, v in config_global.job_position_catalog.items() if v]
    llm_names = [k for k, v in get_obj_from_config_path("routines/matching.yaml")["LLM_CATALOG"].items() if v]
    total_iterations = len(job_positions) * len(llm_names)

    count = 1
    evaluations = []
    for llm_name in llm_names:
        for job_position in job_positions:
            logger.info(f"{'#' * 10} START STEP: {count}/{total_iterations} - {llm_name} - {job_position} {'#' * 10}")
            config: RagConfiguration = get_configuration(
                job_position=job_position,
                matching_llm_name=llm_name,
                requirement_types=config_global.requirement_types,
                ragas_embeddings=config_global.embedding_model,
            )

            evaluations.extend(calculate_metrics(config=config))
            count = count + 1
            logger.info("Now sleeping for 1 minute to reduce traffic")
            time.sleep(60)

    dtf = pd.DataFrame.from_records(evaluations)
    dtf = pd.pivot_table(
        data=dtf,
        index=["candidate", "job_position", "requirement_type", "requirement", "matching_llm"],
        columns="metric_name",
        values="metric_score",
    )
    dtf = dtf.reset_index()
    dtf.columns = dtf.columns.str.upper()

    if any(dtf.isna().sum() > 0):
        logger.warning(f"Detected nan in pivot dataframe: \n{dtf.isna().sum()}")

    config: dict = get_obj_from_config_path("routines/rag.yaml")
    for group in config["GROUPS"]:
        aggregate_metrics(
            dtf=dtf,
            group=group,
            evaluate_on=[
                "ANSWER_RELEVANCY",
                "LLM_CONTEXT_PRECISION_WITHOUT_REFERENCE",
                "FAITHFULNESS",
                "FACTUAL_CORRECTNESS(MODE=PRECISION)",
            ],
            folder=directory,
            filename_root="RAG",
            save_format=config["SAVE_FORMAT"],
        )

    table_rag_preparation(path=directory, save_format=config["SAVE_FORMAT"])

    return
