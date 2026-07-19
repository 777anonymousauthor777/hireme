import os
import shutil
from pathlib import Path
from typing import List, Optional, Tuple
from typing import LiteralString, Union

from core.configuration.matching import MatchingConfiguration
from core.utils.logger import get_logger

logger = get_logger("hireme")


def control_files(txt_folder: str, json_folder: str) -> None:
    # Get lists of all .txt and .json files in the respective folders
    txt_files = [f for f in os.listdir(txt_folder) if f.endswith(".txt")]
    json_files = [f for f in os.listdir(json_folder) if f.endswith(".json")]

    if len(txt_files) != len(json_files):
        logger.warning(f"{txt_folder} and {json_folder} do NOT have same number of elements. Duplicated files?")

    # Extract prefixes from the filenames
    txt_prefixes = set(f.split(".")[0] for f in txt_files)
    json_prefixes = set(f.split("__")[0] for f in json_files)

    # Identify mismatches
    txt_without_json = txt_prefixes - json_prefixes
    json_without_txt = json_prefixes - txt_prefixes

    # Verifying results
    if txt_without_json:
        raise NameError(f"The following .txt files have no associated .json files: {txt_without_json}")
    if json_without_txt:
        raise NameError(f"The following .json files have no associated .txt files: {json_without_txt}")

    return


def check_directories(config: MatchingConfiguration):
    for key in ["REQUIREMENTS", "RESUME", "MATCHING", "DESCRIPTION"]:
        if len(os.listdir(config.directories[key])) == 0:
            raise ImportError(f"{config.directories[key]} is empty")

    if not [c for c in os.listdir(config.directories["DESCRIPTION"]) if c.endswith(".txt")]:
        raise ImportError(f"expected .txt job position in {config.directories['DESCRIPTION']}")

    # Controlling MATCHING and RESUME content
    control_files(txt_folder=config.directories["RESUME"], json_folder=config.directories["MATCHING"])

    return


def associate_files_name(
    folder_a: Path | str,
    folder_b: Path | str,
    extension_a: Optional[str] = None,
    extension_b: Optional[str] = None,
    suffix_a: Optional[str] = None,
    suffix_b: Optional[str] = None,
) -> List[Tuple[str, str]]:
    """
    Matches files from two folders based on common base name (before dot or underscore).

    Parameters:
        folder_a (Path | str): Path to first folder.
        folder_b (Path | str): Path to second folder.
        extension_a (Optional[str]): Only include files from folder A with this extension.
        extension_b (Optional[str]): Only include files from folder B with this extension.
        suffix_a (Optional[str]): Only include files from folder A containing this substring.
        suffix_b (Optional[str]): Only include files from folder B containing this substring.

    Returns:
        List of tuples containing matched (file_a_path, file_b_path).
    """
    folder_a = Path(folder_a)
    folder_b = Path(folder_b)

    def filter_files(folder: Path, extension: Optional[str], suffix: Optional[str]) -> List[Path]:
        files = [f for f in folder.iterdir() if f.is_file()]
        if extension:
            files = [f for f in files if f.name.endswith(extension)]
        if suffix:
            files = [f for f in files if suffix in f.name]
        return files

    files_a = filter_files(folder_a, extension_a, suffix_a)
    files_b = filter_files(folder_b, extension_b, suffix_b)

    def extract_base_name(filename: str) -> str:
        return filename.split(".")[0]  # Customize if needed

    files_b_dict = {extract_base_name(f.name.split("_")[0]): f for f in files_b}

    matched = []
    for file_a in files_a:
        base_a = extract_base_name(file_a.name)
        if base_a in files_b_dict:
            matched.append((file_a.name, files_b_dict[base_a].name))

    return matched


def create_directories(directories: Union[list, str, LiteralString, bytes], prune: bool) -> None:
    if not isinstance(directories, list):
        directories = [directories]

    for directory in directories:
        if not os.path.isdir(directory):
            os.makedirs(directory, exist_ok=True)
            # logger.debug(f"Created directory {directory}")
        else:
            if prune:
                # cleaning at each iteration (faster than deleting manually each time)
                shutil.rmtree(directory)
                os.makedirs(directory, exist_ok=True)
                logger.debug(f"Pruned and created directory {directory}")
            else:
                logger.debug(f"Directory {directory} already existing")

    return
