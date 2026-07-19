import os
from itertools import product

from core.configuration.global_config import GlobalConfiguration
from core.configuration.matching import get_configuration
from core.pipelines.matching.matching import matching
from core.routines.utils import get_run_id
from core.utils.directories import create_directories
from core.utils.load import get_obj_from_config_path
from core.utils.logger import get_logger

os.umask(0o02)
logger = get_logger("hireme")


def matching_scores():
    """
    Run matching for each job position - LLM pair selected
    """

    config_global = GlobalConfiguration()

    job_positions = [k for k, v in config_global.job_position_catalog.items() if v]
    llm_names = [k for k, v in get_obj_from_config_path("routines/matching.yaml")["LLM_CATALOG"].items() if v]
    total_iterations = len(job_positions) * len(llm_names)

    run_id = get_run_id(env=config_global.env)

    for step, (job_position, llm_name) in enumerate(product(job_positions, llm_names), start=1):
        config = get_configuration(
            run_id=run_id,
            job_position=job_position,
            llm_name=llm_name,
            requirement_types=config_global.requirement_types,
        )
        logger.info(f"{'#' * 10} STEP: {step}/{total_iterations} START - {config.llm_name} - {job_position} {'#' * 10}")

        create_directories(directories=config.directories["MATCHING"], prune=False)
        matching(config=config)

    return
