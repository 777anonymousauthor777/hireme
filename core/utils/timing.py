import time

from core.utils.logger import get_logger

logger = get_logger("hireme")


def timing(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()  # Start time
        result = func(*args, **kwargs)
        end_time = time.time()  # End time

        # Calculate elapsed time
        elapsed_time = end_time - start_time

        # Convert to human-readable format: HH:mm:ss
        hours, rem = divmod(elapsed_time, 3600)
        minutes, seconds = divmod(rem, 60)
        readable_time = f"{int(hours):02}:{int(minutes):02}:{int(seconds):02}"

        logger.info(f"method '{func.__qualname__}' executed in {readable_time}")
        return result

    return wrapper
