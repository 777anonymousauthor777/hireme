import os

from core.configuration.entities import Tasks
from core.configuration.tasks import task_map
from core.utils.load import get_obj_from_config_path
from core.utils.logger import get_logger
from core.utils.timing import timing

os.umask(0o02)
logger = get_logger("hireme")


@timing
def hireme_main(tasks: Tasks) -> None:
    for task, execute in tasks.model_dump().items():
        if execute:
            logger.info(f"<><><><><><> {task}: STARTED <><><><><><>")
            routines = task_map[task]
            for routine in routines:
                if routine.__name__ == "matching_scores":
                    experiments = get_obj_from_config_path("routines/matching.yaml")["EXPERIMENTS"]
                    for i in range(1, experiments + 1):
                        logger.info(f"*** EXPERIMENT: {i}/{experiments} STARTED ***")
                        routine()
                elif routine.__name__ == "majority_decision":
                    logger.info(f"*** ULTIMATE DECISION: STARTED ***")
                    routine()
                else:
                    routine()

    return


if __name__ == "__main__":
    from core.configuration.global_config import GlobalConfiguration

    config_global = GlobalConfiguration()
    hireme_main(tasks=config_global.tasks)
