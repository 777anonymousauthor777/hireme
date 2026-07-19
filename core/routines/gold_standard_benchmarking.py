import os
from typing import List

import pandas as pd

from core.configuration.entities import Embeddings
from core.pipelines.gold_standard.ablation import ablation_study
from core.pipelines.gold_standard.evaluation import (
    dataset_preparation,
    evaluate_scores,
    evaluate_reasoning,
    evaluate_quality,
    plot_errors,
)
from core.pipelines.utils.embeddings import get_embedding_model
from core.utils.timing import timing


@timing
def gold_standard_benchmarking(embedding_model_name: Embeddings):
    gold_standard = dataset_preparation(path=os.path.join(os.getenv("FOLDER"), "GOLD_STANDARD/GOLD_STANDARD.xlsx"))

    # running ablation study
    ablation_study(gold_standard=gold_standard)

    performances: List = []
    gold_standard = evaluate_quality(dtf=gold_standard)
    gold_standard, performances = evaluate_scores(dtf=gold_standard, scores=performances)

    embedding_model = get_embedding_model(model_name=embedding_model_name)
    gold_standard, performances = evaluate_reasoning(
        dtf=gold_standard, scores=performances, embedding_model=embedding_model
    )

    plot_errors(dtf=gold_standard)

    # storing performances in a dataset
    df_performances = pd.DataFrame.from_records(performances)
    df_performances.to_csv(os.path.join(os.getenv("FOLDER"), "GOLD_STANDARD/RESULTS/PERFORMANCES.csv"), sep=";")

    return


if __name__ == "__main__":
    gold_standard_benchmarking(embedding_model_name="ADA")
