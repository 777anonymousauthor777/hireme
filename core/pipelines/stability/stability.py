import os
from typing import List, Union, Dict

import numpy as np

from core.configuration.stability import StabilityConfiguration
from core.pipelines.stability.utils import checking_folders_job_position, load_experiments_for_single_resume
from core.utils.logger import get_logger

logger = get_logger("hireme")


def compute_rsd(std_dev: np.floating, average: np.floating) -> Union[int, np.floating]:
    return 0 if average == 0 else std_dev / average


def compute_statistics(evaluations: Dict) -> tuple[dict, dict, dict]:
    """
    Computes the standard deviation and mean of evaluations for each unique identifier (competence, responsibility,
    experience).

    :param evaluations: dictionary of the evaluations on which compute statistics
    :return: Dictionary with standard deviation for each unique ID.
    """

    # Compute standard deviation for each identifier
    std_dev_results = {identifier: np.std(evals) for identifier, evals in evaluations.items()}
    avg_results = {identifier: np.mean(evals) for identifier, evals in evaluations.items()}
    rsd_results = {
        identifier: compute_rsd(std_dev=np.std(evals), average=np.mean(evals))
        for identifier, evals in evaluations.items()
    }

    return std_dev_results, avg_results, rsd_results


def extract_evaluations(json_list: list, category: str) -> Dict:
    """
    For each key "LLM + JOB_POSITION + RESUME_NAME + CATEGORY + REQUIREMENT" extracts the list of evaluations assigned.

    :param json_list: List of JSON objects
    :param category: main key to look for ("required_competencies", "required_responsibilities", "required_experiences")
    """
    evaluations = {}

    # Extract evaluations for each competence, responsibility, or experience
    for json_data in json_list:
        for item in json_data[category]:
            identifier = item["name"]
            evaluation = item["evaluation"]

            if identifier not in evaluations:
                evaluations[identifier] = []
            evaluations[identifier].append(evaluation)

    return evaluations


def compute_stability(config: StabilityConfiguration) -> List[dict]:
    """
    Computing stability across different experiments.
    In particular, given one requirement of a job position and a candidate's resume, stability is computed as the
    standard deviations of the matching score (0, 1 or 2) across different experiments.
    For example, considered candidate ABC and requirement "Python", stability is computed as the standard deviation
    of the N matching scores assigned to the couple (ABC, Python) across N different experiments.

    Output: list with the standard deviation and the average with key:
        LLM + JOB_POSITION + RESUME_NAME + CATEGORY + REQUIREMENT
    """

    checking_folders_job_position(config=config)
    logger.info(f"Elaborating score similarity")

    resumes_names = [
        resume.replace(".json", f"_{config.llm_name}.json") for resume in os.listdir(config.directories["RESUME"])
    ]

    categories = ["required_competencies", "required_responsibilities", "required_experiences"]

    metrics = []

    for i, resume_name in enumerate(resumes_names):
        json_files = load_experiments_for_single_resume(resume_name=resume_name, config=config)
        # Compute standard deviation for each competence
        for cat in categories:
            evaluations = extract_evaluations(json_list=json_files, category=cat)
            std_tmp, avg_tmp, rsd_tmp = compute_statistics(evaluations=evaluations)
            for requirement in std_tmp.keys():
                metric = {
                    "llm": config.llm_name,
                    "job_position": config.job_position,
                    "resume_name": resume_name,
                    "category": cat,
                    "requirement": requirement,
                    "evaluations": evaluations[requirement],
                    "std": std_tmp[requirement],
                    "avg": avg_tmp[requirement],
                    "rsd": rsd_tmp[requirement],
                }
                metrics.append(metric)

    return metrics
