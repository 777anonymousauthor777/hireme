import os
from pathlib import Path
from typing import List, Dict

from core.utils.load import load_json
from core.utils.logger import get_logger

logger = get_logger("hireme")


def collect_candidates_evaluations(path: str, candidates: set, requirements: Dict[str, List[dict]]) -> List[dict]:
    """
    For every candidate and for every requirement extract the list of scores assigned by the LLM to that requirement.
    Useful to compute final evaluation and consensus score.
    """

    candidates_evaluations = {
        candidate: [load_json(Path(path, evaluation)) for evaluation in os.listdir(path) if candidate in evaluation]
        for candidate in candidates
    }

    output = []
    for candidate, evaluations in candidates_evaluations.items():
        for requirement_type in requirements:
            for requirement in requirements[requirement_type]:
                scores: list = []
                reasonings: list = []
                for evaluation in evaluations:
                    matched = [c for c in evaluation[requirement_type] if c["name"] == requirement["name"]][0]
                    scores.append({"model": evaluation["model"], "score": matched["evaluation"]})
                    reasonings.append({"model": evaluation["model"], "reasoning": matched["reasoning"]})
                record = {
                    "candidate": candidate,
                    "requirement_type": requirement_type,
                    "requirement": requirement["name"],
                    "scores": scores,
                    "reasonings": reasonings,
                }
                output.append(record)

    return output
