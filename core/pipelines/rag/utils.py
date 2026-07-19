from copy import deepcopy
from typing import Dict, Any

from datasets import Dataset

from core.configuration.rag import RagConfiguration
from core.pipelines.rag.metrics import CustomMetrics
from core.pipelines.utils.prompt import retrieve_prompt
from core.routines.utils import pydantic_model_description
from core.utils.logger import get_logger

logger = get_logger("hireme")


def get_rag_input(
    config: RagConfiguration,
    metrics: CustomMetrics,
    schema,
    requirement: str,
    matched: dict,
    matched_answer: str,
    prompt_details: dict,
) -> list:
    """
    Returning input necessary for rag task.
    Templates are returned only for evaluation != 0 because by design these metrics are meant for not-predefined
    responses as those we create in case of evaluation == 0, otherwise they are not of interest.
    """

    if matched["evaluation"] == 0:
        raise ValueError("Cannot prepare RAG templates for matching value 0")

    prompts = retrieve_prompt(task="rag", llm_name=config.matching_llm_name)
    prompt_question = prompts["prompt_question"]
    prompt_resume = prompts["prompt_resume"]

    full_evaluation_json_model = {k: v for k, v in pydantic_model_description(schema).items() if k != "references"}
    full_evaluation_json_model = "\n".join([f"- {k}: {v}" for k, v in full_evaluation_json_model.items()])

    reasoning_evaluation_json_model = {k: v for k, v in pydantic_model_description(schema).items() if k == "reasoning"}
    reasoning_evaluation_json_model = "\n".join([f"- {v}" for _, v in reasoning_evaluation_json_model.items()])

    full_prompt_details = deepcopy(prompt_details)
    full_prompt_details["evaluation_json_model"] = full_evaluation_json_model

    reasoning_prompt_details = deepcopy(prompt_details)
    reasoning_prompt_details["evaluation_json_model"] = reasoning_evaluation_json_model

    if isinstance(matched["references"], list):
        matched_references = matched["references"]
    else:
        raise AttributeError(f"References to {requirement} provided in an unexpected format.")

    if not matched_references:
        raise AttributeError(f"No references to {requirement} in the provided resume.")

    ranges = [
        {
            "setting": Dataset.from_dict(
                {
                    "question": [prompt_question.format(**full_prompt_details)],
                    "contexts": [matched_references],
                    "answer": [matched_answer],
                }
            ),
            "metric": metrics.define_metrics(response_relevancy=True),
        },
        {
            "setting": Dataset.from_dict(
                {
                    "question": [prompt_question.format(**full_prompt_details)],
                    "contexts": [matched_references],
                    "answer": [matched_answer],
                }
            ),
            "metric": metrics.define_metrics(context_precision=True),
        },
        {
            "setting": Dataset.from_dict(
                {
                    "question": [prompt_question.format(**reasoning_prompt_details)],
                    "contexts": [matched_references],
                    "answer": [matched["reasoning"]],
                    "ground_truth": [prompt_resume.format(**prompt_details)],
                }
            ),
            "metric": metrics.define_metrics(faithfulness=True),
        },
        {
            "setting": Dataset.from_dict(
                {
                    "answer": matched_references,
                    "ground_truth": [prompt_resume.format(**prompt_details)] * len(matched_references),
                }
            ),
            "metric": metrics.define_metrics(factual_correctness=True),
        },
    ]

    return ranges


def prepare_setting(
    resume: str,
    requirement_type: str,
    requirement: dict,
    matching_schema: Any,
    matching: Dict[str, Any],
    config: RagConfiguration,
) -> list:
    """
    Compute RAG metrics for given key "candidate+resume+requirement_type+requirement".
    This is to be used for multiprocessing.
    """

    prompt_details: Dict[str, str] = {
        "requirement": requirement,
        "requirement_match": matching,
        "resume": resume,
    }

    if requirement_type != "required_experiences":
        matched_answer: str = (
            f"Requirement '{requirement['name']}' is rated '{matching['evaluation']}' because {matching['reasoning']}"
        )
    else:
        matched_answer: str = (
            f"Requirement '{requirement['name']}' is rated "
            f"'{matching['evaluation']}' with minimum required years experience "
            f"'{matching['minimum_required_years_experience']}' and maximum required years experience "
            f"'{matching['maximum_required_years_experience']}' because "
            f"'{matching['reasoning']}'"
        )

    metrics: CustomMetrics = CustomMetrics(ragas_llm=config.ragas_llm, ragas_embeddings=config.ragas_embeddings)

    ranges = get_rag_input(
        config=config,
        metrics=metrics,
        schema=matching_schema,
        requirement=requirement["name"],
        matched=matching,
        matched_answer=matched_answer,
        prompt_details=prompt_details,
    )

    return ranges
