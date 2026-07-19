from core.pipelines.matching.decision import majority_decision
from core.routines.dataset_preparation import dataset_preparation
from core.routines.consensus import consensus
from core.routines.matching import matching_scores
from core.routines.rag import rag_metrics
from core.routines.stability_similarity import stability_similarity


task_map = {
    "DATASET_PREPARATION": [dataset_preparation],
    "MATCHING": [matching_scores, majority_decision],
    "STABILITY": [stability_similarity],
    "RAG": [rag_metrics],
    "CONSENSUS": [consensus],
}
