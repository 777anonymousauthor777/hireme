import json
import os
from pathlib import Path
from typing import List, Dict

import pandas as pd

from core.pipelines.dataset_preparation.utils import create_resume
from core.utils.directories import create_directories
from core.utils.load import load_resumes
from core.utils.logger import get_logger

os.umask(0o02)
logger = get_logger("hireme")


def resume_job_position_preparation(job_positions_map: Dict[str, List[str]], sample_size: int) -> None:
    """
    Extract for job positions and corresponding candidate resumes.

    This function performs the following steps:
    - Loads job position and resume datasets, based on configuration paths.
    - Creates a new 'RESUME' field by concatenating 'HIGHLIGHTS' and 'MOREINFO' for each candidate.
    - For each specified job position:
        - Extracts and saves the job description into a JSON file.
        - Selects a predefined number of candidate resumes associated with the position.
        - Saves each selected candidate resume into individual JSON files.

    Configuration parameters, including input/output paths, job position IDs,
    and number of candidates to extract, are retrieved from a YAML configuration file.

    Raises:
        IndexError: If IDs are not unique in the job position or candidate datasets.

    Returns:
        None
    """

    # data preparation: resume
    resumes: pd.DataFrame = load_resumes()
    resumes.columns = [c.upper() for c in resumes.columns]
    resumes["POSITION"] = resumes["POSITION"].str.upper().apply(lambda x: x.replace(" ", "_"))
    resumes["RESUME"] = create_resume(dtf=resumes)

    # data preparation: job_positions
    job_positions: list = []
    for position in job_positions_map.keys():
        filename = Path(os.getenv("FOLDER"), f"JOB_POSITIONS/{position}.txt")
        with open(filename, "r") as file:
            job_positions.append({"POSITION": position, "LONG DESCRIPTION": file.read()})
    job_positions: pd.DataFrame = pd.DataFrame.from_records(job_positions)

    # verify integrity
    if job_positions["POSITION"].nunique() != job_positions.shape[0]:
        raise IndexError("ids are not unique in job description dataset")
    if resumes["ID"].nunique() != resumes.shape[0]:
        raise IndexError("ids are not unique in candidates dataset")

    # extracting job description and related candidates
    for position in job_positions_map.keys():
        jp = job_positions[job_positions["POSITION"] == position].to_dict(orient="records")[0]

        path_main = os.path.join(os.getenv("FOLDER"), "TO_BE_EVALUATED", position)
        path_description = os.path.join(path_main, "DESCRIPTION")
        path_resume = os.path.join(path_main, "RESUME")

        create_directories(directories=path_main, prune=True)
        create_directories(directories=path_description, prune=True)
        create_directories(directories=path_resume, prune=True)

        filename = os.path.join(str(path_description), f"{position}.json")
        with open(filename, "w", encoding="utf-8") as file:
            json.dump(jp, file, indent=4, ensure_ascii=False)

        candidates = resumes.loc[
            resumes["POSITION"].isin(job_positions_map[position]), ["ID", "POSITION", "RESUME"]
        ].sort_values(by="ID")
        candidates = candidates.head(sample_size)

        candidates["POSITION"] = position
        candidates = candidates.to_dict(orient="records")
        for candidate in candidates:
            filename = os.path.join(str(path_resume), f"{candidate['ID']}.json")
            with open(filename, "w") as file:
                json.dump(candidate, file, indent=4)

        logger.info(f"Selected {len(candidates)} for job position {position}")

    return
