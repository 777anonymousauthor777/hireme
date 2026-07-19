import asyncio
import datetime
import json
import os
from datetime import datetime
from pathlib import Path
from typing import List

from tqdm.asyncio import tqdm_asyncio

from core.configuration.matching import MatchingConfiguration
from core.pipelines.llm import Explanation
from core.pipelines.utils.schema import extract_schema
from core.routines.utils import pydantic_model_description, read_txt_file
from core.utils.logger import get_logger
from core.utils.timing import timing

logger = get_logger("hireme")


async def run_all(settings: List[dict], config: MatchingConfiguration) -> List[dict]:
    """
    Run the evaluation of all requirements listed in input parameter 'settings'.
    Method is async to speed up the process (most of the time spent is to wait for LLMs response), but semaphore is
    granted to avoid html 504 errors (too many requests to LLM). Recommended semaphore: 3.
    """
    semaphore = asyncio.Semaphore(3)
    tasks = [requirement_matching(config=config, setting=setting, semaphore=semaphore) for setting in settings]
    results: list = await tqdm_asyncio.gather(*tasks)
    return results


async def requirement_matching(config: MatchingConfiguration, setting: dict, semaphore) -> dict:
    """
    Return the LLM-generated evaluation for the requirement provided in input parameter 'setting'.
    Method is async to speed up the process (most of the time spent is to wait for LLM response).
    """
    async with semaphore:
        prompt_details = {
            "requirement": setting["requirement"],
            "resume": setting["resume"],
            "evaluation_json_model": setting["evaluation_json_model"],
        }
        explainer = Explanation(
            llm_name=config.llm_name, llm_model=config.llm, task="MATCHING", response_schema=setting["matching_schema"]
        )
        evaluation = await explainer.get_explanation(prompt_details=prompt_details)
        setting["evaluation"] = evaluation
    return setting


def collect_by_candidate(config: MatchingConfiguration, results: List[dict]) -> None:
    """
    Collect all the requirements evaluations pertaining to a candidate and save them in json format with fixed schema.
    Candidates without all the requested skills are not saved.
    """

    candidates = {d["candidate"] for d in results}
    candidates_expected: set = {f.split(".")[0] for f in os.listdir(config.directories["RESUME"])}

    if candidates_expected - candidates:
        logger.critical(f"No skills extracted for candidates: {candidates_expected - candidates}")

    requirement_types = [k for k, v in config.requirement_types.model_dump().items() if v]
    with open(Path(config.directories["REQUIREMENTS"], config.job_position + ".json"), "r") as file:
        tmp = [v for k, v in json.load(file)["requirements"].items() if k in requirement_types]
        requirements_expected = {item["name"] for lst in tmp for item in lst}

    for candidate in candidates:
        evaluations = [d for d in results if d["candidate"] == candidate]
        requirements = {d["requirement"]["name"] for d in evaluations}

        if requirements_expected - requirements:
            logger.critical(f"Ignoring Candidate {candidate}: missing skills {requirements_expected - requirements}")
            continue

        output = {
            "candidate": candidate,
            "step": "matching",
            "job_position": config.job_position,
            "model": config.llm_name,
            "created_at": datetime.now().strftime(format="%Y-%m-%d:%H:%M:%S"),
        }
        for evaluation in evaluations:
            requirement_type = evaluation["requirement_type"]
            if requirement_type not in output:
                output[requirement_type] = [evaluation["evaluation"]]
            else:
                output[requirement_type].append(evaluation["evaluation"])

        filename = f"{candidate}_{config.llm_name}.json"
        path_out = Path(config.directories["MATCHING"], filename)
        with open(path_out, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=4)

    return


@timing
def matching(config: MatchingConfiguration) -> None:
    """
    Leveraging LLMs, each candidate is evaluated according to the requirements listed in the job position considered.
    Criteria are defined in the related prompt and matching schema.
    """

    if config.job_position + ".json" not in os.listdir(config.directories["REQUIREMENTS"]):
        raise ImportError(f"{config.job_position + '.json'} not found in {config.directories['REQUIREMENTS']}")

    with open(Path(config.directories["REQUIREMENTS"], config.job_position + ".json"), "r") as file:
        requirements = json.load(file)["requirements"]

    resumes_names = [f for f in os.listdir(config.directories["RESUME"])]
    if len(resumes_names) == 0:
        raise ImportError(f"{config.directories['RESUME']} is empty")

    requirement_types = [k for k, v in config.requirement_types.model_dump().items() if v]

    settings = []
    for resumes_name in resumes_names:
        candidate = resumes_name.split(".")[0]
        resume = json.loads(read_txt_file(file_path=Path(config.directories["RESUME"], resumes_name)))["RESUME"]
        for requirement_type in requirement_types:
            matching_schema = extract_schema(requirement_type=requirement_type, llm_name=config.llm_name)
            evaluation_json_model: dict = pydantic_model_description(matching_schema)

            # We manually remove this field otherwise the LLM is asked to generate it.
            # Sometimes, LLMs may assign a different "name" value compared to the input one, therefore we prefer
            # to remove it and then re-add it after the LLM elaboration (see class Explanation).
            # The field "name" is not removed from the schema because we want to preserve it (useful for
            # understanding which requirement is processed).
            del evaluation_json_model["name"]

            for requirement in requirements[requirement_type]:
                setting = {
                    "candidate": candidate,
                    "resume": resume,
                    "requirement_type": requirement_type,
                    "matching_schema": matching_schema,
                    "evaluation_json_model": evaluation_json_model,
                    "requirement": requirement,
                }
                settings.append(setting)

    results = asyncio.run(run_all(settings, config))

    collect_by_candidate(config=config, results=results)

    return
