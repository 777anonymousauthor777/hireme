import asyncio
import json
from pathlib import Path
from typing import List

from tqdm.asyncio import tqdm_asyncio

from core.configuration.rag import RagConfiguration
from core.pipelines.rag.metrics import CustomMetrics
from core.pipelines.rag.utils import prepare_setting
from core.pipelines.utils.schema import extract_schema
from core.routines.utils import load_data_by_id
from core.utils.directories import associate_files_name
from core.utils.logger import get_logger
from core.utils.timing import timing

logger = get_logger("hireme")


async def compute_metrics(config, setting, semaphore):
    metric = setting["rag"]["metric"][0]
    dataset = setting["rag"]["setting"]
    metrics: CustomMetrics = CustomMetrics(ragas_llm=config.ragas_llm, ragas_embeddings=config.ragas_embeddings)

    async with semaphore:
        evaluation = await metrics.evaluate_data(metric=metric, dataset=dataset)
        setting["metric_name"] = list(evaluation.keys())[0]
        setting["metric_score"] = list(evaluation.values())[0]

    del setting["rag"]
    setting["matching_llm"] = config.matching_llm_name
    setting["requirement"] = setting["requirement"]["name"]

    return setting


async def run_all(settings: List[dict], config: RagConfiguration) -> List[dict]:
    """
    Run the evaluation of all requirements listed in input parameter 'settings'.
    Method is async to speed up the process (most of the time spent is to wait for LLMs response), but semaphore is
    granted to avoid html 504 errors (too many requests to LLM). Recommended semaphore: 3.
    """
    semaphore = asyncio.Semaphore(10)
    tasks = [compute_metrics(config=config, setting=setting, semaphore=semaphore) for setting in settings]
    results: list = await tqdm_asyncio.gather(*tasks)
    return results


@timing
def calculate_metrics(config: RagConfiguration) -> list:
    """
    Computing RAG metrics for each "job position - resume" pair in scope.
    Metrics are computed on each requirement of the job position iteratively.
    Metrics are returned only for evaluation != 0 because by design these metrics are meant for not-predefined
    responses as those we create in case of evaluation == 0, otherwise they are not of interest.
    """

    with open(Path(config.directories["REQUIREMENTS"], config.job_position + ".json"), "r") as file:
        requirements = json.load(file)["requirements"]

    files = associate_files_name(
        folder_a=config.directories["RESUME"],
        folder_b=config.directories["MATCHING"],
        extension_a=".json",
        extension_b=".json",
        suffix_a=None,
        suffix_b=config.matching_llm_name,
    )

    # every record of this list is the evaluation of a candidate compared to a specific requirement.
    # In each record, all its RAG metrics are collected.
    settings: list = []
    for j, (name_txt, name_json) in enumerate(files):
        candidate = name_txt.split(".")[0]
        # loading txt and json file
        resume: str = load_data_by_id(file_path=Path(config.directories["RESUME"], name_txt))["RESUME"]
        matching = load_data_by_id(file_path=Path(config.directories["MATCHING"], name_json))

        for requirement_type in [k for k, v in config.requirement_types.model_dump().items() if v]:
            matching_schema = extract_schema(requirement_type=requirement_type, llm_name=config.matching_llm_name)
            for i, requirement in enumerate(requirements[requirement_type]):
                matched = [c for c in matching[requirement_type] if requirement["name"] == c["name"]][0]
                if matched["evaluation"] != 0:
                    rag_metrics = prepare_setting(
                        resume=resume,
                        requirement_type=requirement_type,
                        requirement=requirement,
                        matching_schema=matching_schema,
                        matching=matched,
                        config=config,
                    )
                    for metric in rag_metrics:
                        setting = {
                            "candidate": candidate,
                            "job_position": config.job_position,
                            "requirement_type": requirement_type,
                            "requirement": requirement,
                            "rag": metric,
                        }
                        settings.append(setting)

    evaluations = asyncio.run(run_all(settings, config))

    # also saving the evaluations as backup of the run (in case you want to run only "aggregate" later).
    filename = f"RAG_{config.job_position}_{config.matching_llm_name}.json"
    path_out = Path(config.directories["RAG"], filename)
    with open(path_out, "w", encoding="utf-8") as f:
        json.dump(evaluations, f, ensure_ascii=False, indent=4)

    logger.info(f"Metrics saved at {path_out}")

    return evaluations
