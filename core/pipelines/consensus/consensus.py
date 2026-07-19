import copy
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from math import log2
from pathlib import Path
from typing import List

from datasets import tqdm

from core.configuration.consensus import ConsensusConfiguration
from core.pipelines.stability.similarity import compute_cosine_similarity
from core.pipelines.utils.embeddings import generate_embeddings_list_sentences
from core.pipelines.utils.evaluations import collect_candidates_evaluations
from core.utils.logger import get_logger
from core.utils.timing import timing

logger = get_logger("hireme")


def consensus_score(scores: List[int], scale: list) -> float:
    """
    Computing consensus score for a list of evaluation scores provided.
    Attention point: as reported in the original paper, denominator d should be the range of the scale considered,
    that is d = max(scale) - min(scale).
    However, with this configuration, in case of all scores equal to the max of the list, it occurs that:
        mu = max(scale)
        for k = min(scale) --> abs(LV_k - mu_k) = abs(min(scale) - max(scale)) = d, with this latter equality by
            definition of range.
        for k = min(scale) ---> log2(1 - abs(LV_k - mu_k) / d) = log2(1 - d/d) = log2(1-1) = log(0) which is not defined

    Consequently, we keep d = max(scale)
    """

    if not all(isinstance(v, int) for v in scale):
        raise ValueError("scale must be of integer only values")

    n = len(scores)
    iterator = range(min(scale), max(scale) + 1)
    d = max(scale)

    frequencies = {k: 0 for k in iterator}
    for evaluation in scores:
        for value in iterator:
            if evaluation == value:
                frequencies[value] += 1

    relative_frequencies = {k: v / n for k, v in frequencies.items()}
    mu = sum(relative_frequencies[k] * k for k in iterator)

    return 1 + sum(relative_frequencies[j] * log2(1 - abs(j - mu) / d) for j in iterator)


def process_evaluation(evaluation: dict, config: ConsensusConfiguration) -> dict:
    # Instantiate inside the worker (better when using multithreading to avoid race conditions and not only)

    scores = [v["score"] for v in evaluation["scores"]]
    reasonings = [v["reasoning"] for v in evaluation["reasonings"]]

    evaluation = copy.deepcopy(evaluation)
    evaluation["job_position"] = config.job_position

    # This "+ 1" and scale "[1, 2, 3]" is to avoid 0-values in the denominator of the consensus score
    evaluation["consensus"] = consensus_score(scores=[v + 1 for v in scores], scale=[1, 2, 3])

    embeddings = generate_embeddings_list_sentences(texts=reasonings, embeddings_engine=config.embedding_model)
    evaluation["cosine_similarity"], _ = compute_cosine_similarity(texts=reasonings, embeddings=embeddings)

    return evaluation


@timing
def compute_consensus(config: ConsensusConfiguration) -> List[dict]:
    """
    Extracting and computing consensus score for each candidate-requirement pair.
    """

    logger.info(f"### Consensus: {config.job_position} ###")

    candidates = {resume.split("_")[0] for resume in os.listdir(config.directories["MATCHING"])}

    candidates_evaluation = collect_candidates_evaluations(
        path=config.directories["MATCHING"],
        candidates=candidates,
        requirements=config.requirements,
    )

    results = []
    fn = partial(process_evaluation, config=config)
    with ThreadPoolExecutor(max_workers=config.threads) as executor:
        for result in tqdm(
            executor.map(fn, candidates_evaluation), total=len(candidates_evaluation), desc="Computing Consensus"
        ):
            results.append(result)

    # also saving the evaluations as backup of the run (in case you want to run only "aggregate" later).
    filename = f"CONSENSUS_{config.job_position}.json"
    path_out = Path(config.directories["CONSENSUS"], filename)
    with open(path_out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    logger.info(f"Consensus saved at {path_out}")

    return results
