import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Union

import pandas as pd
from datasets import tqdm

from core.configuration.decision import DecisionConfiguration, get_configuration
from core.configuration.global_config import GlobalConfiguration
from core.pipelines.matching.utils import select_safe_majority
from core.pipelines.stability.similarity import compute_cosine_similarity
from core.pipelines.utils.embeddings import generate_embeddings_list_sentences
from core.pipelines.utils.evaluations import collect_candidates_evaluations
from core.utils.directories import create_directories
from core.utils.logger import get_logger
from providers.layerAI.ada import ADA
from providers.layerAI.embedding_model_on_prem import EmbeddingModelOnPrem

logger = get_logger("hireme")


def final_decision(evaluation: dict, embedding_model: Union[ADA, EmbeddingModelOnPrem]) -> dict:
    values = [v["score"] for v in evaluation["scores"]]
    majority = select_safe_majority(values=values)
    evaluation["final_evaluation"] = majority

    # In order to guarantee alignment between score and reasoning, the final reasoning must be chosen among those
    # having final score as the most_common_value.
    # Otherwise, you may have cases such as score "0" and reasoning "the candidate has the requirement because..."
    models_to_select = [d["model"] for d in evaluation["scores"] if d["score"] == majority]
    reasonings = [d["reasoning"] for d in evaluation["reasonings"] if d["model"] in models_to_select]
    if len(reasonings) > 1:
        embeddings = generate_embeddings_list_sentences(texts=reasonings, embeddings_engine=embedding_model)
        _, evaluation["final_reasoning"] = compute_cosine_similarity(texts=reasonings, embeddings=embeddings)
    elif len(reasonings) == 1:
        evaluation["final_reasoning"] = reasonings[0]
    else:
        raise ValueError("reasonings list is empty")

    return evaluation


def majority_decision():
    config_global = GlobalConfiguration()
    job_positions = [k for k, v in config_global.job_position_catalog.items() if v]

    scores = []
    for jp in job_positions:
        config: DecisionConfiguration = get_configuration(
            job_position=jp,
            requirement_types=config_global.requirement_types,
            embedding_model=config_global.embedding_model,
        )

        candidates = {resume.split("_")[0] for resume in os.listdir(config.directories["MATCHING"])}
        candidates_evaluation = collect_candidates_evaluations(
            path=config.directories["MATCHING"],
            candidates=candidates,
            requirements=config.requirements,
        )

        for evaluation in candidates_evaluation:
            evaluation["job_position"] = jp

        scores.extend(candidates_evaluation)

    # Computing for each requirement the final score and reasoning
    results = []
    fn = partial(final_decision, embedding_model=config_global.embedding_model)
    with ThreadPoolExecutor(max_workers=config_global.threads) as executor:
        for result in tqdm(executor.map(fn, scores), total=len(scores), desc="Computing Final Decision"):
            results.append(result)

    evaluation = pd.DataFrame.from_records(results)
    evaluation.columns = evaluation.columns.str.upper()
    evaluation["KEY"] = evaluation.apply(
        lambda x: "§".join(x[col] for col in ["CANDIDATE", "JOB_POSITION", "REQUIREMENT_TYPE", "REQUIREMENT"]), axis=1
    )
    evaluation.set_index("KEY", inplace=True)

    path = Path(os.getenv("FOLDER"), "DECISION")
    create_directories(directories=[path], prune=True)
    pd.to_pickle(evaluation, os.path.join(os.getenv("MY_HOME"), path, "DECISION.pickle"))
    evaluation.to_csv(os.path.join(os.getenv("MY_HOME"), path, "DECISION.csv"), sep=";")

    return
