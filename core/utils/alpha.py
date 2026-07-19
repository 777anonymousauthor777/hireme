from pathlib import Path
from typing import List

import pandas as pd
from krippendorff import krippendorff

from core.utils.saving import saving_dtf


def compute_alpha(dtf: pd.DataFrame, columns: List[str]) -> float:
    ratings = dtf[columns].T.values
    alpha = krippendorff.alpha(reliability_data=ratings, level_of_measurement="ordinal")

    return alpha


def compute_alpha_stability(evaluations: List[dict], group: List[str], save_format: dict, folder: str | Path) -> None:
    dtf = pd.DataFrame.from_records(evaluations)
    dtf.columns = dtf.columns.str.upper()

    columns = [f"EVALUATION_{i + 1}" for i in range(len(dtf["EVALUATIONS"].iloc[0]))]
    scores_expanded = pd.DataFrame(
        dtf["EVALUATIONS"].tolist(),
        columns=columns,
    )
    dtf = pd.concat([dtf, scores_expanded], axis=1)

    alphas = dtf.groupby(group).apply(lambda g: compute_alpha(dtf=g, columns=columns))
    alphas = round(alphas, 4)
    alphas.name = "RSD_ALPHA"
    alphas = alphas.reset_index()

    filename = "alpha_groupby_" + "_".join(group).lower()
    filename = filename.upper()

    saving_dtf(dtf=alphas, folder=folder, filename=filename, save_format=save_format)

    return
