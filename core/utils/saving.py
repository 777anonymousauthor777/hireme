import json
from pathlib import Path

import pandas as pd

from core.utils.logger import get_logger

logger = get_logger("hireme")


def saving_dtf(dtf: pd.DataFrame, folder: str | Path, filename: str, save_format: dict) -> None:
    if save_format.get("CSV", False):
        path_out = Path(folder, filename + ".csv")
        dtf.to_csv(path_out, index=False, sep=";")
        logger.info(f"Global computation saved at {path_out}")

    if save_format.get("JSON", False):
        path_out = Path(folder, filename + ".json")
        with open(path_out, "w", encoding="utf-8") as f:
            json.dump(dtf.to_dict(orient="records"), f, ensure_ascii=False, indent=4)
        logger.info(f"Global computation saved at {path_out}")

    return
