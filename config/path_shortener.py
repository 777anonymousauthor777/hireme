import logging
import os

from colorlog import ColoredFormatter


def short_path_name(record: logging.LogRecord):
    full_path = record.pathname
    parts = full_path.split(os.sep)
    # starting from 8th level (adjust as needed)
    shortened_path = os.sep.join(parts[5:])
    record.short_pathname = f"...{os.sep}{shortened_path}"
    return record


class ShortPathFormatter(logging.Formatter):
    def format(self, record):
        # Customize the pathname to show only the last few parts
        record = short_path_name(record)
        return super().format(record)


class ColoredShortPathFormatter(ColoredFormatter):
    def format(self, record):
        record = short_path_name(record)
        return super().format(record)
