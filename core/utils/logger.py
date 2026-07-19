import json
import logging
import logging.config
import os
from getpass import getuser

from core.utils.load import _get_config_path

_logger = None  # noqa#


def get_logger(str_name_log: str) -> logging.Logger:
    """
    Method to assure that there is only one instance of Logger such that they don't go in concurrency
    """
    global _logger
    if _logger is None:  # noqa
        # print("Creating new logger")
        _logger = create_logger(str_name_log)
    # else:
    # print("returning old logger")
    return _logger  # noqa


class LoggerError(Exception):
    def __init__(self, msg):
        self.msg = msg

    def __str__(self):
        return self.msg


dct_log_levels = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


def create_logger(str_name_log: str) -> logging.Logger:
    # check if logger already exists
    logger = logging.getLogger(str_name_log)
    if logger.handlers:
        return logger

    str_config_path = _get_config_path()

    with open(os.path.join(str_config_path, "logging_config.json"), "r") as f:
        dct_logging_conf = json.load(f)

    # check if str_name_log is given as logger in the JSON file
    if str_name_log not in dct_logging_conf["loggers"]:
        raise LoggerError(f"{str_name_log} not found in the logging configuration file.")

    output_path = os.getenv("FOLDER")
    os.makedirs(output_path, exist_ok=True)
    if not os.path.exists(output_path):
        os.mkdir(output_path)
    for handler in dct_logging_conf["handlers"]:
        if "filename" in dct_logging_conf["handlers"][handler]:
            output_path = output_path.replace(":USER", getuser())
            log_path = os.path.join(output_path, dct_logging_conf["handlers"][handler]["filename"])
            dct_logging_conf["handlers"][handler]["filename"] = log_path

    # Apply the logging configuration
    logging.config.dictConfig(dct_logging_conf)

    # Retrieve the logger
    logger = logging.getLogger(str_name_log)

    if "LOG_LEVEL" in os.environ:
        str_log_level = os.environ.get("LOG_LEVEL")
        logger.setLevel(dct_log_levels[str_log_level])

    if not logger.handlers:
        logging.error(f"Logger {str_name_log} is not created successfully.")

    return logger
