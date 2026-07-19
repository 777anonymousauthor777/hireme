import os

import pandas as pd

from core.configuration.global_config import GlobalConfiguration
from core.configuration.stability import get_configuration, StabilityConfiguration
from core.pipelines.stability.similarity import compute_similarity
from core.pipelines.stability.stability import compute_stability
from core.utils.aggregate import aggregate_metrics, table_stability_preparation
from core.utils.alpha import compute_alpha_stability
from core.utils.directories import create_directories
from core.utils.load import get_obj_from_config_path
from core.utils.logger import get_logger
from core.utils.timing import timing

logger = get_logger("hireme")


@timing
def stability_similarity():
    """
    Compute stability
    """

    config_global = GlobalConfiguration()

    directory = os.path.join(os.getenv("FOLDER"), "STABILITY")
    create_directories(directories=directory, prune=True)

    job_positions = [k for k, v in config_global.job_position_catalog.items() if v]
    llm_names = [k for k, v in get_obj_from_config_path("routines/matching.yaml")["LLM_CATALOG"].items() if v]
    total_iterations = len(job_positions) * len(llm_names)

    # Dictionary in which results are stored. Later used for aggregations.
    metrics = {"STABILITY": [], "SIMILARITY": []}

    count = 1
    for llm_name in llm_names:
        for job_position in job_positions:
            logger.info(f"{'#' * 10} STEP: {count}/{total_iterations} STARTED - {llm_name} - {job_position} {'#' * 10}")
            config: StabilityConfiguration = get_configuration(
                job_position=job_position,
                llm_name=llm_name,
                requirement_types=config_global.requirement_types,
                threads=config_global.threads,
                embedding_model=config_global.embedding_model,
            )

            metrics["STABILITY"].extend(compute_stability(config=config))
            metrics["SIMILARITY"].extend(compute_similarity(config=config))
            count = count + 1

    dtf_stability = pd.DataFrame.from_records(metrics["STABILITY"])
    dtf_stability.columns = dtf_stability.columns.str.upper()
    dtf_similarity = pd.DataFrame.from_records(metrics["SIMILARITY"])
    dtf_similarity.columns = dtf_similarity.columns.str.upper()

    config: dict = get_obj_from_config_path("routines/stability.yaml")
    for group in config["GROUPS"]:
        aggregate_metrics(
            dtf=dtf_stability,
            group=group,
            evaluate_on=["STD", "AVG", "RSD"],
            folder=directory,
            filename_root="stability",
            save_format=config["SAVE_FORMAT"],
        )
        compute_alpha_stability(
            evaluations=metrics["STABILITY"],
            group=group,
            save_format=config["SAVE_FORMAT"],
            folder=directory,
        )
        aggregate_metrics(
            dtf=dtf_similarity,
            group=group,
            evaluate_on=["EMBEDDING_COSINE", "BLEU", "ROUGE-1", "ROUGE-L"],
            folder=directory,
            filename_root="similarity",
            save_format=config["SAVE_FORMAT"],
        )

    table_stability_preparation(path=directory, save_format=config["SAVE_FORMAT"])

    return
