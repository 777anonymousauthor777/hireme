import os
from itertools import combinations

import pandas as pd

from core.pipelines.dataset_preparation.utils import create_resume
from core.pipelines.matching.utils import select_safe_majority
from core.utils.directories import create_directories
from core.utils.load import get_obj_from_config_path, load_resumes
from core.utils.logger import get_logger
from core.utils.plot import plot_confusion_matrix, plot_upset

logger = get_logger("hireme")


def compute_accuracy(predictions: pd.Series, ground_truth: pd.Series, digits: int = 4) -> float:
    """
    Wrapper for computing rounded accuracy.
    """
    return round(sum(pd.Series(predictions == ground_truth)) / len(predictions) * 100, digits)


def final_score(evaluation: dict, llm_names: list):
    """
    Compute the final scores but only considering the list of models provided.
    """
    return select_safe_majority(values=[v["score"] for v in evaluation if v["model"] in llm_names])


def ablation_study(gold_standard: pd.DataFrame):
    """
    This ablation study has the goal to assess which combination of the models used reaches the highest performance in
    terms of accuracy. Highest hope is that the combination which accounts for all models is the best.
    Performances are evaluated with respect to a sample on which recruiters provided gold standard.
    Important elements:
        ground_truth: scores and explanations provided by recruiters;
        evaluations: llm-generated scores and explanations
    """

    path = os.path.join(os.getenv("FOLDER"), "GOLD_STANDARD")

    path_out = os.path.join(path, "ABLATION")
    create_directories(directories=[path_out], prune=True)

    evaluations = pd.read_pickle(os.path.join(os.getenv("FOLDER"), "DECISION/DECISION.pickle"))
    evaluations = evaluations.loc[gold_standard.index].copy()

    # extracting name of the LLMs used for evaluation directly from the dataset
    series_llm = evaluations["SCORES"].apply(lambda x: sorted(v["model"] for v in x))
    if len(set(series_llm.astype(str))) != 1:
        raise ValueError("Records are not evaluated by same LLMs")
    llm_names = series_llm.iloc[0]

    if llm_names != [k for k, v in get_obj_from_config_path("routines/matching.yaml")["LLM_CATALOG"].items() if v]:
        logger.warning("LLMs used in gold_standard are not those specified in hireme.yaml")

    all_ablation_combinations = []
    for r in range(1, len(llm_names) + 1):
        combos = list(combinations(llm_names, r))
        all_ablation_combinations.extend(combos)

    # Print all combinations accuracy
    scores = []
    for combo in all_ablation_combinations:
        gt_scores = gold_standard["GT_SCORE"]
        llm_scores = evaluations["SCORES"].apply(
            lambda x: select_safe_majority(values=[v["score"] for v in x if v["model"] in combo])
        )
        scores.append({"COMBO": combo, "ACCURACY": compute_accuracy(predictions=llm_scores, ground_truth=gt_scores)})

    df_accuracies_combined = pd.DataFrame.from_records(scores)
    df_accuracies_combined.sort_values(by="ACCURACY", ascending=False, inplace=True, ignore_index=True)
    df_accuracies_combined.to_csv(os.path.join(path_out, "ACCURACY_COMBINED_MODELS.csv"), sep=";", index=False)

    # --------- Plotting Upset Plot of the ablation step --------- #

    plot_config = get_obj_from_config_path("plots/plots.yaml")["ACCURACY_UPSET"]
    combo_data = df_accuracies_combined.to_dict(orient="records")
    combo_data = {d["COMBO"]: d["ACCURACY"] for d in combo_data}
    combo_colors = {("GPT", "GEMMA", "LLAMA", "MIXTRAL", "QWEN"): "green"}

    plot_upset(
        combo_data=combo_data,
        combo_colors=combo_colors,
        path=os.path.join(path_out, "COMBINATIONS_UPSET"),
        **plot_config,
    )

    # ------------------------------------------------------------ #

    # Now evaluating the individual accuracy of each model and printing its own confusion matrix.
    scores = []
    models = pd.concat([evaluations, gold_standard["GT_SCORE"]], axis=1)
    for llm in llm_names:
        models[f"{llm}_SCORE"] = models["SCORES"].apply(lambda x: [d["score"] for d in x if d["model"] == llm][0])
        models[f"{llm}_REASONING"] = models["REASONINGS"].apply(
            lambda x: [d["reasoning"] for d in x if d["model"] == llm][0]
        )
        scores.append(
            {
                "MODEL": llm,
                "ACCURACY": compute_accuracy(predictions=models[f"{llm}_SCORE"], ground_truth=models["GT_SCORE"]),
            }
        )
        plot_config = get_obj_from_config_path("plots/plots.yaml")["ERRORS_CM"]
        plot_confusion_matrix(
            ground_truth=models["GT_SCORE"],
            predictions=models[f"{llm}_SCORE"],
            labels=[0, 1, 2],
            path=os.path.join(path_out, f"CM_{llm}"),
            **plot_config,
        )
    df = pd.DataFrame.from_records(scores)
    df.to_csv(os.path.join(path_out, "ACCURACY_INDIVIDUAL_MODELS.csv"), sep=";", index=False)

    # joining resume content to ease evaluation
    resumes: pd.DataFrame = load_resumes()
    resumes.columns = [c.upper() for c in resumes.columns]
    # standardize resume content as done in core/pipelines/sources/resume_job_position.py
    resumes["RESUME"] = create_resume(dtf=resumes)
    resumes.rename({"ID": "CANDIDATE"}, axis=1, inplace=True)

    models = pd.merge(models, resumes[["CANDIDATE", "RESUME"]], how="left", on="CANDIDATE")

    models.to_csv(
        os.path.join(path_out, "MATCHING_SCORES.csv"),
        sep=";",
        index=False,
    )

    return
