from typing import Dict, List, Sequence

import numpy as np
from ragas import aevaluate
from ragas.metrics import ResponseRelevancy, Faithfulness, FactualCorrectness, LLMContextPrecisionWithoutReference
from ragas.metrics.base import Metric
from ragas.run_config import RunConfig

from core.pipelines.rag.ragas_layer import CustomRagasLLM, CustomRagasEmbeddings
from core.utils.logger import get_logger

logger = get_logger("hireme")


class CustomMetrics:
    def __init__(self, ragas_llm, ragas_embeddings):
        self.evaluator_llm = CustomRagasLLM(model=ragas_llm)
        self.evaluator_embed = CustomRagasEmbeddings(embedding_model=ragas_embeddings)

        self.response_relevancy = ResponseRelevancy()
        self.context_precision = LLMContextPrecisionWithoutReference()
        self.faithfulness = Faithfulness()
        self.factual_correctness = FactualCorrectness(mode="precision")

    @staticmethod
    def averaging_scores(input_data: Dict[str, List[float]], digits: int = 6) -> Dict[str, float]:
        """
        Compute the average score for each metric and round the results to a specified number of digits.

        Args:
            input_data (Dict[str, List[float]]):
                A dictionary where each key represents a metric name and each value is a list of numeric scores.
            digits (int, optional):
                Number of decimal places to round the averaged values to. Defaults to 6.

        Returns: Dict[str, float]: A dictionary mapping each metric name to its rounded average score.

        Example: averaging_scores({"accuracy": [0.9, 0.92, 0.88], "f1": [0.8, 0.82, 0.81]}, digits=3)
                 ---> {'accuracy': 0.9, 'f1': 0.81}
        """

        output: dict = {}
        for metric in input_data:
            output[metric] = round(np.average(input_data[metric]), ndigits=digits)

        return output

    def define_metrics(
        self,
        response_relevancy: bool = False,
        context_precision: bool = False,
        faithfulness: bool = False,
        factual_correctness: bool = False,
    ) -> Sequence[Metric]:
        metrics = []

        if response_relevancy:
            metrics.append(self.response_relevancy)
        if context_precision:
            metrics.append(self.context_precision)
        if faithfulness:
            metrics.append(self.faithfulness)
        if factual_correctness:
            metrics.append(self.factual_correctness)

        return metrics

    async def evaluate_data(
        self,
        metric,
        dataset,
        timeout: int = 300,
    ) -> dict:
        scores = await aevaluate(
            metrics=[metric],
            dataset=dataset,
            llm=self.evaluator_llm,
            embeddings=self.evaluator_embed,
            run_config=RunConfig(timeout=timeout),
            show_progress=False,
        )

        scores = scores._scores_dict  # noqa
        scores = self.averaging_scores(input_data=scores)

        if len(scores) > 1:
            raise KeyError("scores have more than 1 key --> more than 1 metric evaluated")

        return scores
