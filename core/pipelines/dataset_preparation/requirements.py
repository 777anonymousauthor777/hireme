import asyncio
import json
from pathlib import Path
from typing import Dict, List

from core.configuration.entities import LLM
from core.configuration.requirements import RequirementsConfiguration
from core.configuration.requirements import get_configuration
from core.pipelines.dataset_preparation.schema import Matching
from core.pipelines.llm import Explanation
from core.routines.utils import pydantic_model_description
from core.utils.directories import create_directories
from core.utils.logger import get_logger
from core.utils.timing import timing

logger = get_logger("hireme")


def extract_requirements(config: RequirementsConfiguration):
    """
    Extract requirements from a textual job position (string) and store them in a JSON file
    """

    job_position_filename = config.job_position + ".json"

    # loading job position
    logger.debug(f"Loading Job Position {Path(config.directories['DESCRIPTION'], job_position_filename)}")
    with open(Path(config.directories["DESCRIPTION"], job_position_filename), "r", encoding="utf-8") as file:
        job_position = json.load(file)["LONG DESCRIPTION"]

    # loading txt and json file

    prompt_details: Dict[str, str] = {
        "job_position": job_position,
        "evaluation_json_model": json.dumps(pydantic_model_description(Matching), ensure_ascii=False),
    }

    logger.info(f"extracting requirements with {config.llm_name}")

    explainer = Explanation(
        llm_name=config.llm_name, llm_model=config.llm, task="DATASET_PREPARATION", response_schema=Matching
    )
    requirements = asyncio.run(explainer.get_explanation(prompt_details=prompt_details))
    requirements = {"job_position": config.job_position, "model": config.llm_name, "requirements": requirements}

    create_directories(config.directories["REQUIREMENTS"], prune=True)

    path_out = Path(config.directories["REQUIREMENTS"], job_position_filename)
    with Path.open(path_out, "w", encoding="utf-8") as f:
        json.dump(requirements, f, ensure_ascii=False, indent=4)

    logger.info(f"Job position parsed and saved at {path_out}")

    return


@timing
def extract_requirements_all_job_positions(job_positions: List[str], llm_name: LLM) -> None:
    """
    Routine to iteratively extract the requirements from the job positions declared in routines/dataset_preparation.yaml
    """

    for job_position in job_positions:
        config = get_configuration(
            job_position=job_position,
            llm_name=llm_name,
        )
        extract_requirements(config=config)

    return
