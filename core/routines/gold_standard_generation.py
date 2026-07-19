import os

import pandas as pd

from core.pipelines.dataset_preparation.utils import create_resume
from core.utils.directories import create_directories
from core.utils.load import load_resumes
from core.utils.logger import get_logger
from core.utils.timing import timing

logger = get_logger("hireme")


@timing
def gold_standard_generation():
    """
    Extract a sample of records on which human evaluators will compute the ground truth.
    Sample size is 300.
    Records are stratified by job position and final score, with sampled rows selected for each category in the first
    and last bin once sorted by consensus.
    Hence, 60 records are extracted by job position, with 20 for each final score (0,1,2).
    Out of these 20, 9 are with the highest consensus, 8 with the lowest and 3 with median.
    """

    path_decision = os.path.join(os.getenv("FOLDER"), "DECISION/DECISION.pickle")
    path_consensus = os.path.join(os.getenv("FOLDER"), "CONSENSUS/SCORE_AGREEMENT_DATAFRAME.pickle")

    # loading gold_standard
    evaluations = pd.merge(
        pd.read_pickle(path_decision),
        pd.read_pickle(path_consensus)[["CONSENSUS", "COSINE_SIMILARITY"]],
        how="left",
        left_index=True,
        right_index=True,
    )

    # extracting sample
    positions = list(set(evaluations["JOB_POSITION"]))
    samples: list = []
    for jp in positions:
        dtf_jp = evaluations[evaluations["JOB_POSITION"] == jp].copy()
        dtf_jp.sort_values(by=["CONSENSUS"], ascending=False, ignore_index=False, inplace=True)

        for score in [0, 1, 2]:
            dtf_tmp = dtf_jp[dtf_jp["FINAL_EVALUATION"] == score].copy()
            half_idx = round(dtf_tmp.shape[0] / 2)
            middle = [half_idx, half_idx + 1, half_idx + 2]
            samples.append(dtf_tmp.head(9))
            samples.append(dtf_tmp.iloc[middle])
            samples.append(dtf_tmp.tail(8))

    sample = pd.concat(samples, axis=0)

    # joining resume content to ease evaluation
    resumes: pd.DataFrame = load_resumes()
    resumes.columns = [c.upper() for c in resumes.columns]
    # standardize resume content as done in core/pipelines/sources/resume_job_position.py
    resumes["RESUME"] = create_resume(dtf=resumes)
    resumes.rename({"ID": "CANDIDATE"}, axis=1, inplace=True)

    sample = pd.merge(sample.reset_index(), resumes[["CANDIDATE", "RESUME"]], how="left", on="CANDIDATE")
    sample.set_index("KEY", inplace=True)

    # saving output as pickle and xlsx
    path = os.path.join(os.getenv("FOLDER"), "GOLD_STANDARD")
    create_directories(path, prune=True)
    pd.to_pickle(sample, os.path.join(path, "gold_standard_template.pickle"))
    sample.to_excel(os.path.join(path, "gold_standard_template.xlsx"), index=True)

    return


if __name__ == "__main__":
    # Uncomment in cas you want to generate the dataset for recruiters evaluation.
    gold_standard_generation()
