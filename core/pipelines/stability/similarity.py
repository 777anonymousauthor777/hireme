import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Union

import numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from core.configuration.stability import StabilityConfiguration
from core.pipelines.stability.utils import checking_folders_job_position, load_experiments_for_single_resume
from core.pipelines.utils.embeddings import generate_embeddings_list_sentences
from core.utils.logger import get_logger
from core.utils.timing import timing
from providers.layerAI.ada import ADA
from providers.layerAI.embedding_model_on_prem import EmbeddingModelOnPrem

logger = get_logger("hireme")


def extract_reasoning_by_category(json_list: list, key_name: str, config: StabilityConfiguration) -> Dict[str, list]:
    """
    Groups reasoning texts by a specific identifier (competence, responsibility, experience).

    :param json_list: List of JSON objects.
    :param key_name: Main key (e.g. "required_competencies", "required_responsibilities", "required_experiences").
    :param config: environment configurations for the run.
    :return: Dict[identifier -> List of reasoning texts]
    """

    with open(Path(config.directories["REQUIREMENTS"], f"{config.job_position}.json"), "r", encoding="utf-8") as f:
        requirements = json.load(f)["requirements"][key_name]

    category_reasoning = {requirement["name"]: [] for requirement in requirements}

    for requirement in category_reasoning.keys():
        for json_data in json_list:
            for matching in json_data[key_name]:
                if matching["name"] == requirement:
                    category_reasoning[requirement].append(matching["reasoning"])
        if len(category_reasoning[requirement]) != config.count_experiments:
            raise ValueError(f"Expected {config.count_experiments} records for requirement {requirement}")

    return category_reasoning


def compute_bleu_rouge_similarity(texts: list) -> tuple[float, float, float]:
    """
    Computes BLEU and ROUGE-1 & ROUGE-L similarity scores for all pairs of reasoning texts.

    :param texts: List of reasoning texts for the same identifier.
    :return: A tuple (BLEU, ROUGE-1, ROUGE-L)
    """

    if len(texts) < 2:
        raise ValueError("Provided less than 2 phrases. Cannot compute BLEU nor ROUGE")

    bleu_scores = []
    rouge1_scores = []
    rougeL_scores = []

    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)

    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            reference = [texts[i].split()]  # Tokenized reference text
            candidate = texts[j].split()  # Tokenized candidate text
            smoothie = SmoothingFunction()
            bleu_score = sentence_bleu(reference, candidate, smoothing_function=smoothie.method4)  # noqa

            rouge_result = scorer.score(texts[i], texts[j])
            rouge1_score = rouge_result["rouge1"].fmeasure
            rougeL_score = rouge_result["rougeL"].fmeasure

            bleu_scores.append(bleu_score)
            rouge1_scores.append(rouge1_score)
            rougeL_scores.append(rougeL_score)

    return float(np.mean(bleu_scores)), float(np.mean(rouge1_scores)), float(np.mean(rougeL_scores))


def similarity_one_vs_many(
    sentence_one: str, sentence_many: list[str], embeddings_engine: Union[ADA, EmbeddingModelOnPrem]
) -> float:
    """
    Compute cosine similarity of a single sentence compared to the centroid of many sentences.
    """
    # Convert ground truth to embeddings and Compute the centroid (mean vector)
    embeddings_gt = [np.array(embeddings_engine.get_embedding(t)) for t in sentence_many]
    centroid = np.mean(embeddings_gt, axis=0)

    # convert sentence to embeddings
    embeddings_sentence = [np.array(embeddings_engine.get_embedding(sentence_one))]

    similarity = cosine_similarity([centroid], embeddings_sentence)[0]

    return similarity


def compute_cosine_similarity(texts: list, embeddings: list) -> tuple[float, str]:
    """
    Computes the mean cosine similarity for all pairs of reasoning texts in `texts`.
    Moreover, the sentence which is closer to the centroid is returned as "most similar sentence".

    :param texts: List of reasoning texts for the same identifier (e.g., same competence).
    :param embeddings: embeddings of the input texts.
    :return: A tuple with single float representing the average pairwise cosine similarity and the most similar sentence
    """

    if len(texts) < 2:
        raise ValueError("Provided less than 2 phrases. Cannot compute cosine similarity")

    # 1. Compute the centroid (mean vector)
    centroid = np.mean(embeddings, axis=0)

    # 2. Compute cosine similarity of each sentence embedding to the centroid
    similarities = cosine_similarity([centroid], embeddings)[0]

    # 3. Find sentence with the highest similarity to the centroid
    most_similar_index = np.argmax(similarities)
    most_similar_sentence = texts[most_similar_index]

    # Return the average of those pairwise similarities
    return float(np.mean(similarities)), most_similar_sentence


def process_requirement(
    resume_name: str, category: str, requirement: str, texts: List[str], config: StabilityConfiguration
) -> dict:
    embeddings = generate_embeddings_list_sentences(texts=texts, embeddings_engine=config.embedding_model)
    embedding_sim, most_similar_sentence = compute_cosine_similarity(texts=texts, embeddings=embeddings)
    bleu_score, rouge1_score, rougeL_score = compute_bleu_rouge_similarity(texts=texts)
    return {
        "llm": config.llm_name,
        "job_position": config.job_position,
        "resume_name": resume_name,
        "category": category,
        "requirement": requirement,
        "texts": texts,
        "most_similar_sentence": most_similar_sentence,
        "embedding_cosine": embedding_sim,
        "BLEU": bleu_score,
        "ROUGE-1": rouge1_score,
        "ROUGE-L": rougeL_score,
    }


@timing
def compute_similarity(config: StabilityConfiguration) -> List[dict]:
    """
    Given an LLM, a job position and the relative matching evaluations (at least 2 per candidate), compute similarity
    metrics on the textual motivations ("reasoning") returned by the LLM.
    In particular, metrics calculated are cosine similarity, BLEU, ROUGE-1 and ROUGE-L.
    Scores are returned per single resume and grouped by requirement category (competence/responsibility/experience).
    """

    checking_folders_job_position(config=config)
    resumes_names = [
        resume.replace(".json", f"_{config.llm_name}.json") for resume in os.listdir(config.directories["RESUME"])
    ]

    categories = ["required_competencies", "required_responsibilities", "required_experiences"]

    tasks = []
    for i, resume_name in enumerate(resumes_names):
        json_files = load_experiments_for_single_resume(resume_name=resume_name, config=config)
        for category in categories:
            reasonings: dict = extract_reasoning_by_category(json_list=json_files, key_name=category, config=config)
            for requirement, texts in reasonings.items():
                tasks.append((resume_name, category, requirement, texts, config))

    metrics = []
    # multithreading with "submit" (not with "map") because we have more than 1 input parameters to pass.
    with ThreadPoolExecutor(max_workers=config.threads) as executor:
        # in the following, *task because inputs are passed as ordered tuple.
        future_to_task = {executor.submit(process_requirement, *task): task for task in tasks}
        for future in tqdm(as_completed(future_to_task), total=len(future_to_task), desc="Computing Similarity"):
            result = future.result()
            metrics.append(result)

    return metrics
