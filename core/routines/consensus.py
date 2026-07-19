import os
from pathlib import Path

import pandas as pd

from core.configuration.consensus import ConsensusConfiguration, get_configuration
from core.configuration.global_config import GlobalConfiguration
from core.pipelines.consensus.consensus import compute_consensus
from core.utils.aggregate import aggregate_metrics
from core.utils.directories import create_directories
from core.utils.load import get_obj_from_config_path
from core.utils.logger import get_logger
from core.utils.timing import timing

logger = get_logger("hireme")


@timing
def consensus() -> None:
    """
    Iteratively extracting consensus score for every job position considered.
    Values are then aggregated according to the logic indicated in "config/routines/consensus.yaml"
    """

    folder = Path(os.getenv("FOLDER"), "CONSENSUS")
    create_directories(directories=[folder], prune=True)

    config_global = GlobalConfiguration()

    job_positions = [k for k, v in config_global.job_position_catalog.items() if v]

    scores = []
    for jp in job_positions:
        config: ConsensusConfiguration = get_configuration(
            job_position=jp,
            requirement_types=config_global.requirement_types,
            threads=config_global.threads,
            embedding_model=config_global.embedding_model,
        )
        scores.extend(compute_consensus(config=config))

    # needed for golden_standard_generation pipeline
    pd.to_pickle(scores, Path(folder, "SCORE_AGREEMENT_LIST.pickle"))

    score_agreement = pd.DataFrame.from_records(scores)
    score_agreement.columns = score_agreement.columns.str.upper()
    score_agreement["KEY"] = score_agreement.apply(
        lambda x: "§".join(x[col] for col in ["CANDIDATE", "JOB_POSITION", "REQUIREMENT_TYPE", "REQUIREMENT"]), axis=1
    )
    score_agreement.set_index("KEY", inplace=True)

    filename = "SCORE_AGREEMENT_DATAFRAME"
    score_agreement.to_csv(Path(folder, f"{filename}.csv"), index=False, sep=";")
    pd.to_pickle(score_agreement, Path(folder, f"{filename}.pickle"))
    logger.info(f"Global computation saved at {folder}")

    config = get_obj_from_config_path("routines/consensus.yaml")
    for group in config["GROUPS"]:
        aggregate_metrics(
            dtf=score_agreement,
            group=group,
            evaluate_on=["CONSENSUS", "COSINE_SIMILARITY"],
            folder=folder,
            filename_root="CONSENSUS",
            save_format=config["SAVE_FORMAT"],
        )

    return
