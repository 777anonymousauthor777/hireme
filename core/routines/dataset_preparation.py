import os

from core.configuration.global_config import GlobalConfiguration
from core.pipelines.dataset_preparation.resume_job_position import resume_job_position_preparation
from core.pipelines.dataset_preparation.requirements import extract_requirements_all_job_positions
from core.utils.load import get_obj_from_config_path
from core.utils.logger import get_logger
from core.utils.timing import timing

os.umask(0o02)
logger = get_logger("hireme")


@timing
def dataset_preparation() -> None:
    """
    Preparing datasets with both resumes and job positions to be evaluated.
    """

    config_global = GlobalConfiguration()
    job_positions = [k for k, v in config_global.job_position_catalog.items() if v]

    config = get_obj_from_config_path("routines/dataset_preparation.yaml")

    if not set(job_positions).issubset(config["JOB_POSITIONS"].keys()):
        raise ValueError("Job positions selected are not defined in routines/dataset_preparation.yaml")

    job_positions_map = {k: v for k, v in config["JOB_POSITIONS"].items() if k in job_positions}

    resume_job_position_preparation(job_positions_map=job_positions_map, sample_size=config["CV_CANDIDATES"])
    extract_requirements_all_job_positions(job_positions=job_positions, llm_name=config["LLM"])

    return
