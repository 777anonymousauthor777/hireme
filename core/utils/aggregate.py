from pathlib import Path
from typing import List, Union

import pandas as pd

from core.utils.logger import get_logger
from core.utils.saving import saving_dtf

logger = get_logger("hireme")


def aggregate_metrics(
    dtf: pd.DataFrame,
    group: List[str],
    evaluate_on: List[str],
    folder: str | Path,
    filename_root: str,
    save_format: dict,
    digits: int | None = 4,
):
    """
    Aggregate and save mean metric values by group or overall.

    Groups the DataFrame by specified columns (or computes overall means if `group` is "OVERALL"),
    averages selected metric columns, optionally rounds the results, and saves the output
    using `saving_dtf`.

    Args:
        dtf (pd.DataFrame): Input DataFrame with evaluation metrics.
        group (List[str] or str): Columns to group by, or "OVERALL" for global averages.
        evaluate_on (List[str]): Metric columns to average.
        folder (str or Path): Output directory.
        filename_root (str): Base name for the saved file.
        save_format (dict): Output format specification.
        digits (int, optional): Decimal precision for rounding. Defaults to 4.
    """

    if isinstance(group, list):
        aggregate = dtf.groupby(group)[evaluate_on].mean().reset_index()
        name = "_".join(group).lower()
    elif group == "OVERALL":
        aggregate = dtf[evaluate_on].mean().rename("SCORE")
        aggregate.index.name = "METRIC"
        aggregate = aggregate.reset_index()
        name = group
    else:
        raise NotImplementedError("Don't know how to aggregate")

    if digits:
        aggregate = aggregate.round(digits)

    filename = f"{filename_root}_groupby_{name}".upper()
    saving_dtf(dtf=aggregate, folder=folder, filename=filename, save_format=save_format)

    return


def _prepare_dtf(df: pd.DataFrame, column_detail: str) -> pd.DataFrame:
    df.rename({column_detail: "Detail Level"}, axis=1, inplace=True)
    df.set_index(["Detail Level", "LLM"], inplace=True)
    df.sort_index(level=[0, 1], ascending=True, inplace=True)
    return df


def table_stability_preparation(path: Union[str, Path], save_format: dict) -> None:
    dtf_stability_jp = _prepare_dtf(
        df=pd.read_csv(Path(path, "STABILITY_GROUPBY_JOB_POSITION_LLM.csv"), sep=";"), column_detail="JOB_POSITION"
    )
    dtf_alpha_jp = _prepare_dtf(
        df=pd.read_csv(Path(path, "ALPHA_GROUPBY_JOB_POSITION_LLM.csv"), sep=";"), column_detail="JOB_POSITION"
    )
    dtf_similarity_jp = _prepare_dtf(
        df=pd.read_csv(Path(path, "SIMILARITY_GROUPBY_JOB_POSITION_LLM.csv"), sep=";"), column_detail="JOB_POSITION"
    )
    dtf_stability_cat = _prepare_dtf(
        df=pd.read_csv(Path(path, "STABILITY_GROUPBY_CATEGORY_LLM.csv"), sep=";"), column_detail="CATEGORY"
    )
    dtf_alpha_cat = _prepare_dtf(
        df=pd.read_csv(Path(path, "ALPHA_GROUPBY_CATEGORY_LLM.csv"), sep=";"), column_detail="CATEGORY"
    )
    dtf_similarity_cat = _prepare_dtf(
        df=pd.read_csv(Path(path, "SIMILARITY_GROUPBY_CATEGORY_LLM.csv"), sep=";"), column_detail="CATEGORY"
    )

    dtf = pd.concat(
        [
            pd.concat([dtf_stability_jp, dtf_alpha_jp, dtf_similarity_jp], axis=1, verify_integrity=True),
            pd.concat([dtf_stability_cat, dtf_alpha_cat, dtf_similarity_cat], axis=1, verify_integrity=True),
        ],
        axis=0,
        verify_integrity=True,
    )

    dtf.reset_index(inplace=True)

    dtf["Detail Level"] = dtf["Detail Level"].apply(
        lambda x: " ".join([c[0].upper() + c[1:].lower() for c in x.split("_")])
    )
    dtf["Detail Level"] = dtf["Detail Level"].apply(lambda x: x.replace("Required ", ""))
    dtf["LLM"] = dtf["LLM"].apply(lambda x: x if x == "GPT" else x[0].upper() + x[1:].lower())

    saving_dtf(dtf=dtf, folder=path, filename="STABILITY", save_format=save_format)

    return


def table_rag_preparation(path: Union[str, Path], save_format: dict) -> None:
    dtf_rag_jp = pd.read_csv(Path(path, "RAG_GROUPBY_JOB_POSITION_MATCHING_LLM.csv"), sep=";")
    dtf_rag_jp.rename({"MATCHING_LLM": "LLM"}, axis=1, inplace=True)
    dtf_rag_jp = _prepare_dtf(df=dtf_rag_jp, column_detail="JOB_POSITION")

    dtf_rag_category = pd.read_csv(Path(path, "RAG_GROUPBY_REQUIREMENT_TYPE_MATCHING_LLM.csv"), sep=";")
    dtf_rag_category.rename({"MATCHING_LLM": "LLM", "REQUIREMENT_TYPE": "CATEGORY"}, axis=1, inplace=True)
    dtf_rag_category = _prepare_dtf(df=dtf_rag_category, column_detail="CATEGORY")

    dtf = pd.concat([dtf_rag_jp, dtf_rag_category], axis=0, verify_integrity=True)
    dtf.reset_index(inplace=True)

    dtf.rename(
        {
            "ANSWER_RELEVANCY": "Response Relevancy",
            "CONTEXT_PRECISION": "Context Precision",
            "FAITHFULNESS": "Faithfulness",
            "FACTUAL_CORRECTNESS": "Factual Correctness",
        },
        axis=1,
        inplace=True,
    )

    dtf["Detail Level"] = dtf["Detail Level"].apply(
        lambda x: " ".join([c[0].upper() + c[1:].lower() for c in x.split("_")])
    )
    dtf["Detail Level"] = dtf["Detail Level"].apply(lambda x: x.replace("Required ", ""))
    dtf["LLM"] = dtf["LLM"].apply(lambda x: x if x == "GPT" else x[0].upper() + x[1:].lower())

    saving_dtf(dtf=dtf, save_format=save_format, filename="RAG", folder=path)

    return
