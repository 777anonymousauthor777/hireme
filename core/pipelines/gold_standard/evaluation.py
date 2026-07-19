import os
from typing import List, Tuple, Union

import numpy as np
import pandas as pd
from datasets import tqdm

from core.pipelines.matching.utils import select_safe_majority, select_majority_median
from core.pipelines.stability.similarity import compute_cosine_similarity, similarity_one_vs_many
from core.pipelines.utils.embeddings import generate_embeddings_list_sentences
from core.utils.alpha import compute_alpha
from core.utils.directories import create_directories
from core.utils.load import get_obj_from_config_path
from core.utils.logger import get_logger
from core.utils.plot import plot_confusion_matrix, plot_barchart
from providers.layerAI.ada import ADA
from providers.layerAI.embedding_model_on_prem import EmbeddingModelOnPrem

logger = get_logger("hireme")


def dataset_preparation(path: str) -> pd.DataFrame:
    columns_baseline = [
        "KEY",
        "JOB_POSITION",
        "REQUIREMENT_TYPE",
        "REQUIREMENT",
        "FINAL_EVALUATION",
        "FINAL_REASONING",
    ]
    columns_quantitative = [
        "KEY",
        "GT_SCORE",
        "FLAG_CORRECT",
        "ERROR_TAXONOMY",
        "ERROR_MOTIVATION",
        "GROUND_TRUTH_SCORE_EVAL_1",
        "GROUND_TRUTH_REASONING_EVAL_1",
        "GROUND_TRUTH_SCORE_EVAL_2",
        "GROUND_TRUTH_REASONING_EVAL_2",
        "GROUND_TRUTH_SCORE_EVAL_3",
        "GROUND_TRUTH_REASONING_EVAL_3",
    ]

    columns_qualitative = [
        "KEY",
        "PERTINENCE_EVAL_1",
        "COMPLETENESS_EVAL_1",
        "REASONING_EVAL_1",
        "NATURALNESS_EVAL_1",
        "PERTINENCE_EVAL_2",
        "COMPLETENESS_EVAL_2",
        "REASONING_EVAL_2",
        "NATURALNESS_EVAL_2",
        "PERTINENCE_EVAL_3",
        "COMPLETENESS_EVAL_3",
        "REASONING_EVAL_3",
        "NATURALNESS_EVAL_3",
    ]

    sheets = {
        "BASELINE": columns_baseline,
        "QUANTITATIVE": columns_quantitative,
        "QUALITATIVE": columns_qualitative,
    }

    lst = []
    for sheet, columns in sheets.items():
        dtf_tmp = pd.read_excel(path, sheet_name=sheet)[columns]
        dtf_tmp.set_index(["KEY"], inplace=True)
        lst.append(dtf_tmp)

    evaluation = pd.concat(lst, axis=1, verify_integrity=True)
    evaluation.columns = ["_".join(c.strip().split(" ")) for c in evaluation.columns]
    evaluation = evaluation[sorted(evaluation.columns)]

    jp_expected = [k for k, v in get_obj_from_config_path("routines/hireme.yaml")["JOB_POSITION_CATALOG"].items() if v]
    if set(evaluation["JOB_POSITION"]) != set(jp_expected):
        logger.warning("Job Position in gold_standard are not those specified in hireme.yaml")

    return evaluation


def evaluate_scores(dtf: pd.DataFrame, scores: List[dict]) -> Tuple[pd.DataFrame, List[dict]]:
    columns = [c for c in dtf if "GROUND_TRUTH_SCORE" in c]
    dtf["DISTINCT_EVALUATIONS"] = dtf[columns].nunique(axis=1)
    dtf["SAME_EVALUATION"] = (dtf["DISTINCT_EVALUATIONS"] == 1).astype(int)
    logger.info(f"% of same evaluation among all evaluators is {dtf['SAME_EVALUATION'].sum() / len(dtf)}")

    ########################
    # KRIPPENDORFF'S ALPHA #
    ########################

    alpha = compute_alpha(dtf=dtf, columns=columns)
    scores.append({"METRIC": "ALPHA", "SCORE": alpha})
    logger.info(f"krippendorff's alpha is {alpha}")

    ############
    # ACCURACY #
    ############

    accuracy = round(sum(dtf["FLAG_CORRECT"]) / len(dtf) * 100, 4)
    scores.append({"METRIC": "ACCURACY", "SCORE": accuracy})
    logger.info(f"Accuracy overall is {accuracy}")

    percentage_match = dtf.groupby("JOB_POSITION")["FLAG_CORRECT"].agg(["sum", "count"])
    percentage_match["percentage"] = percentage_match["sum"] / percentage_match["count"]
    logger.info(f"Accuracy at Job Position Level is: {percentage_match}")

    return dtf, scores


def select_sentences(series: pd.Series) -> List[str]:
    """
    Extracting sentences which are pertinent to scores equal to the ground truth.
    """

    sentences: list = []
    columns = [c for c in series.index if "GROUND_TRUTH_SCORE_EVAL" in c]
    for col in columns:
        count = col[-1]
        if series[col] == series["GT_SCORE"]:
            sentences.append(series[f"GROUND_TRUTH_REASONING_EVAL_{count}"])

    # removing duplicated sentences (for example default "Requirement not found")
    sentences = list(set(sentences))

    return sentences


def evaluate_reasoning(
    dtf: pd.DataFrame, scores: List[dict], embedding_model: Union[ADA, EmbeddingModelOnPrem]
) -> Tuple[pd.DataFrame, List[dict]]:
    # returning the list of sentence constituting the ground truth.
    # On these we will compute the centroid and the similarity
    dtf["GT_REASONING"] = dtf.apply(lambda x: select_sentences(x), axis=1)

    # cosine similarity among recruiters
    columns = [c for c in dtf if "GROUND_TRUTH_REASONING" in c]
    for i in tqdm(dtf.index, total=len(dtf), desc="Computing Similarity Inter-Evaluators"):
        texts = dtf.loc[i, columns].to_list()
        embeddings = generate_embeddings_list_sentences(texts=texts, embeddings_engine=embedding_model)
        cs, _ = compute_cosine_similarity(texts=texts, embeddings=embeddings)
        dtf.loc[i, "SIMILARITY"] = cs
    similarity_recruiters = dtf["SIMILARITY"].mean()
    logger.info(f"Average similarity inter-evaluators is {similarity_recruiters}")

    # Computing similarities for cases where at least one answer != 0 (otherwise all defaults)
    columns = [c for c in dtf if "GROUND_TRUTH_SCORE" in c]
    similarity_recruiters_no_0 = dtf.loc[
        dtf[columns].apply(lambda x: any(y > 0 for y in x), axis=1), "SIMILARITY"
    ].mean()
    logger.info(f"Average similarity inter-evaluators (0-scores excluded) 0 is {similarity_recruiters_no_0}")

    scores.append({"METRIC": "SIMILARITY_RECRUITERS", "SCORE": similarity_recruiters})
    scores.append({"METRIC": "SIMILARITY_RECRUITERS_NO_0", "SCORE": similarity_recruiters_no_0})

    # cosine similarity among LLM and ground truth
    for i in tqdm(dtf.index, total=len(dtf), desc="Computing Similarity Ground Truth"):
        dtf.loc[i, "GT_SIMILARITY"] = similarity_one_vs_many(
            sentence_one=dtf.loc[i, "FINAL_REASONING"],
            sentence_many=dtf.loc[i, "GT_REASONING"],
            embeddings_engine=embedding_model,
        )
    similarity = dtf["GT_SIMILARITY"].mean()
    logger.info(f"Average similarity compared to ground truth is {similarity}")
    scores.append({"METRIC": "SIMILARITY_LLM_GT", "SCORE": similarity})

    return dtf, scores


def evaluate_quality(dtf: pd.DataFrame):
    path_main = os.path.join(os.getenv("FOLDER"), "GOLD_STANDARD/RESULTS")
    create_directories(directories=[path_main], prune=True)
    metrics = ["PERTINENCE", "COMPLETENESS", "REASONING", "NATURALNESS"]

    for metric in metrics:
        columns = [c for c in dtf if c.startswith(f"{metric}_EVAL")]
        dtf[metric] = dtf[columns].apply(
            lambda x: select_majority_median(x.tolist()) if any(pd.notna(s) for s in x) else np.nan, axis=1
        )

    dimensions = ["JOB_POSITION", "REQUIREMENT_TYPE", "FINAL_EVALUATION"]
    columns = dimensions + metrics
    scores = dtf.loc[dtf["FINAL_EVALUATION"] > 0, columns].copy()

    collection = []
    for dim in dimensions:
        collection.append(scores.groupby([dim])[metrics].agg(select_safe_majority))
    # overall score for metric
    overall = pd.DataFrame(scores[metrics].apply(lambda x: select_safe_majority(x), axis=0).rename("Overall")).T
    collection.append(overall)
    results = pd.concat(collection, axis=0)

    results.index = [f"LLM-Eval {c}" if isinstance(c, int) else c for c in results.index]
    results.index = [" ".join([w[0].upper() + w[1:].lower() for w in c.split("_")]) for c in results.index]
    results.index = [str(c).replace("Required ", "") for c in results.index]

    results.to_csv(os.path.join(path_main, "QUALITATIVE_EVALUATION.csv"), sep=";")

    # collecting detail of scores for each combination
    collection = []
    for dim in dimensions:
        collection.append(scores.groupby(dim)[metrics].agg(lambda x: x.value_counts().to_dict()))
    breakdown = pd.concat(collection, axis=0)

    breakdown.index = [f"LLM-Eval {c}" if isinstance(c, int) else c for c in breakdown.index]
    breakdown.index = [" ".join([w[0].upper() + w[1:].lower() for w in c.split("_")]) for c in breakdown.index]
    breakdown.index = [str(c).replace("Required ", "") for c in breakdown.index]

    breakdown.to_csv(os.path.join(path_main, "QUALITATIVE_EVALUATION_BREAKDOWN.csv"), sep=";")

    return dtf


def plot_errors(dtf: pd.DataFrame) -> None:
    """
    Plot the following graphs for explorations and presentations:
        1. Errors taxonomy frequency barchart;
        2. Confusion matrix of the LLM-generated scores vs Ground Truth;
    """

    path_errors = os.path.join(os.getenv("FOLDER"), "GOLD_STANDARD/ERRORS")
    create_directories(directories=[path_errors], prune=True)

    # no extension, save in png and svg
    plot_config = get_obj_from_config_path("plots/plots.yaml")["ERRORS_BARCHART"]
    plot_barchart(
        series=dtf["ERROR_TAXONOMY"].value_counts(),
        path=os.path.join(path_errors, "ERRORS_BARCHART"),
        **plot_config,
    )

    # no extension, save in png and svg
    plot_config = get_obj_from_config_path("plots/plots.yaml")["ERRORS_CM"]
    plot_confusion_matrix(
        ground_truth=dtf["GT_SCORE"],
        predictions=dtf["FINAL_EVALUATION"],
        labels=[0, 1, 2],
        path=os.path.join(path_errors, "CONFUSION_MATRIX"),
        **plot_config,
    )

    return
