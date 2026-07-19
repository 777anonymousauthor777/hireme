import json
import os
from pathlib import Path

from core.configuration.stability import StabilityConfiguration
from core.utils.logger import get_logger

logger = get_logger("hireme")


def load_json_files_with_prefix(directory: Path, filename_prefix: str):
    """
    Loads all JSON files in the given directory that start with `filename_prefix`.

    :param directory: A Path object representing the directory.
    :param filename_prefix: The prefix to filter JSON files.
    :return: List of loaded JSON objects.
    """
    if not directory.is_dir():
        raise ValueError(f"Provided path {directory} is not a directory.")

    json_data_list = []

    # Find files starting with `filename_prefix` and ending with `.json`
    for json_file in directory.glob(f"{filename_prefix}*.json"):
        with json_file.open("r", encoding="utf-8") as f:
            json_data_list.append(json.load(f))

    return json_data_list


def load_experiments_for_single_resume(resume_name: str, config: StabilityConfiguration):
    json_data: list = []
    for directory in config.directories["MATCHING"]:
        with open(os.path.join(str(directory), resume_name), "r") as file:
            json_data.append(json.load(file))

    return json_data


def checking_folders_job_position(config: StabilityConfiguration):
    """
    Checking whether each resume related to a certain job position received a matching score in every experiment done.
    Raises an error otherwise.
    """

    if len(config.directories["MATCHING"]) < 2:
        raise ValueError("Comparing outcomes of less than 2 runs")

    resumes_expected = {
        f.replace(".json", f"_{config.llm_name}.json") for f in os.listdir(config.directories["RESUME"])
    }

    for directory in config.directories["MATCHING"]:
        resumes_directory = {f for f in os.listdir(directory) if (config.llm_name in f)}
        if resumes_directory != resumes_expected:
            raise FileNotFoundError(
                f"MODEL: {config.llm_name} - Missing resumes in {directory} are {resumes_expected - resumes_directory}"
            )

    return
